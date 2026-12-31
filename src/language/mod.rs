//! Controlled Russian for learning class membership and abilities.
//! Only attributed assertions train the predictor. Inference is read-only.
mod graph;
mod parser;
mod render;

use crate::{
    storage::{self, Store},
    Brain,
};
use graph::{positive_edge, Graph};
pub use graph::{Answer, Step, Verdict, MAX_HOPS, MAX_VISITS};
use parser::Input;
pub use render::HELP;
use std::path::Path;

pub const DIM: usize = 512;
pub const MAX_CLAIMS: usize = 512;
pub const MAX_SOURCES: usize = 8;
const PREFIX: &str = "ru/v1/";
const MAX_PROBES: usize = 16;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Не распознал фразу. Введите /помощь.")]
    Syntax,
    #[error("Источник уже сообщил обратное. Для замены начните с «исправь».")]
    Opposite,
    #[error("У этого источника нет такого утверждения для исправления.")]
    Missing,
    #[error("Нет ожидающего вопроса. Введите «спроси меня».")]
    NoQuestion,
    #[error("Достигнут предел утверждений или источников.")]
    Capacity,
    #[error("Откройте отдельную базу для языкового режима.")]
    Archive,
    #[error("Запись не удалась. Откройте базу заново.")]
    Closed,
    #[error(transparent)]
    Storage(#[from] storage::Error),
    #[error(transparent)]
    Signal(#[from] crate::InputError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    Is,
    Can,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub subject: String,
    pub relation: Relation,
    pub object: String,
}
impl Claim {
    fn membership(subject: &str, object: &str) -> Self {
        Self {
            subject: subject.into(),
            relation: Relation::Is,
            object: object.into(),
        }
    }
    fn key(&self) -> String {
        let r = match self.relation {
            Relation::Is => "is",
            Relation::Can => "can",
        };
        format!("{PREFIX}{r}/{}/{}", self.subject, self.object)
    }
    fn from_key(key: &str) -> Option<Self> {
        let (r, text) = key.strip_prefix(PREFIX)?.split_once('/')?;
        let (a, b) = text.split_once('/')?;
        let relation = match r {
            "is" => Relation::Is,
            "can" => Relation::Can,
            _ => return None,
        };
        (parser::term(a) && parser::term(b)).then(|| Self {
            subject: a.into(),
            relation,
            object: b.into(),
        })
    }
}

#[derive(Debug, PartialEq)]
pub enum Response {
    Learned {
        episode: u64,
        previous: f32,
        answer: Answer,
    },
    Repeated,
    Summary {
        answers: Vec<Answer>,
        truncated: bool,
    },
    Answer(Answer),
    Guess {
        score: f32,
        yes: usize,
        no: usize,
    },
    Prompt(Claim),
    NoCandidate,
    Source(String),
    Help,
}

pub struct Dialogue {
    brain: Brain,
    graph: Graph,
    store: Option<Store>,
    source: String,
    pending: Option<Claim>,
    closed: bool,
    cursor: usize,
    transfer: bool,
}

impl Default for Dialogue {
    fn default() -> Self {
        Self {
            brain: Brain::new(DIM),
            graph: Graph::default(),
            store: None,
            source: "я".into(),
            pending: None,
            closed: false,
            cursor: 0,
            transfer: true,
        }
    }
}
impl Dialogue {
    /// In-memory ablation. Omit only the class-by-skill input to the predictor.
    pub fn without_class_features() -> Self {
        Self {
            transfer: false,
            ..Self::default()
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let (store, brain) = Store::open(path.as_ref(), DIM)?;
        let mut graph = Graph::default();
        for b in brain.knowledge().beliefs() {
            if b.key.starts_with(PREFIX) {
                let claim = Claim::from_key(&b.key).ok_or(Error::Archive)?;
                if b.evidence.is_empty()
                    || b.evidence.len() > MAX_SOURCES
                    || graph.count == MAX_CLAIMS
                    || b.evidence
                        .iter()
                        .any(|(s, v)| !parser::term(s) || v.abs() != 1.)
                {
                    return Err(Error::Archive);
                }
                graph.insert(&claim);
            }
        }
        if brain.memory().total() > 0 && graph.count == 0 {
            return Err(Error::Archive);
        }
        Ok(Self {
            brain,
            store: Some(store),
            graph,
            source: "я".into(),
            pending: None,
            closed: false,
            cursor: 0,
            transfer: true,
        })
    }

    pub fn episodes(&self) -> usize {
        self.brain.memory().total()
    }

    // Separate blocks for the two roles, the ordered pair, and shared skills.
    // Hash collisions affect forecasts only. Proofs use the original strings.
    fn features(&self, c: &Claim) -> [f32; DIM] {
        let mut x = [0.; DIM];
        let hash = |s: &str| crc32fast::hash(s.as_bytes()) as usize;
        x[hash(&c.subject) % 64] = 0.35;
        x[64 + hash(&format!("{:?}/{}", c.relation, c.object)) % 64] = 0.35;
        x[128 + hash(&c.key()) % 128] = 0.65;
        if self.transfer && c.relation == Relation::Can {
            for group in self
                .graph
                .parents
                .get(&c.subject)
                .into_iter()
                .flatten()
                .take(8)
            {
                if positive_edge(&self.brain, &Claim::membership(&c.subject, group)).is_some() {
                    x[256 + hash(&format!("{group}/{}", c.object)) % 256] = 1.;
                }
            }
        }
        x
    }

    // An independent comparison, never a proof. Each peer contributes at
    // most one vote, regardless of the number of sources or shared classes.
    fn peers(&self, c: &Claim) -> (usize, usize) {
        let Some(parents) = self.graph.parents.get(&c.subject) else {
            return (0, 0);
        };
        let mut yes = 0;
        let mut no = 0;
        for (peer, groups) in &self.graph.parents {
            if peer == &c.subject
                || !groups.iter().any(|g| {
                    parents.contains(g)
                        && positive_edge(&self.brain, &Claim::membership(&c.subject, g)).is_some()
                        && positive_edge(&self.brain, &Claim::membership(peer, g)).is_some()
                })
            {
                continue;
            }
            let facts = graph::evidence(
                &self.brain,
                &Claim {
                    subject: peer.clone(),
                    ..c.clone()
                },
            );
            match (
                facts.iter().any(|s| s.positive),
                facts.iter().any(|s| !s.positive),
            ) {
                (true, false) => yes += 1,
                (false, true) => no += 1,
                _ => {}
            }
        }
        (yes, no)
    }

    fn predict(&mut self, c: &Claim) -> Result<f32, Error> {
        let x = self.features(c);
        Ok(self.brain.predict(&x)?)
    }

    fn teach(&mut self, c: Claim, yes: bool, fix: bool) -> Result<Response, Error> {
        let strength = if yes { 1. } else { -1. };
        let key = c.key();
        let k = self.brain.knowledge();
        let old = k.find(&key).map(|i| &k.beliefs()[i]);
        let previous = old.and_then(|b| b.evidence.get(&self.source));
        match previous {
            Some(&v) if v == strength => return Ok(Response::Repeated),
            Some(_) if !fix => return Err(Error::Opposite),
            None if fix => return Err(Error::Missing),
            None if old.is_some_and(|b| b.evidence.len() >= MAX_SOURCES) => {
                return Err(Error::Capacity)
            }
            _ => {}
        }
        let new = old.is_none();
        if new && self.graph.count >= MAX_CLAIMS {
            return Err(Error::Capacity);
        }
        let features = self.features(&c);
        let report = self.brain.try_experience(&key, &features, strength)?;
        self.brain
            .knowledge_mut()
            .evidence(report.belief_id, &self.source, strength);
        if let Some(db) = &mut self.store {
            if let Err(e) = db.commit(&mut self.brain) {
                self.closed = true;
                return Err(e.into());
            }
        }
        if new {
            self.graph.insert(&c);
        }
        Ok(Response::Learned {
            episode: report.episode_id,
            previous: report.prediction,
            answer: self.graph.answer(&self.brain, &c),
        })
    }

    fn next_question(&mut self) -> Result<Response, Error> {
        // Bounded proposals, one eligible topic per subject. Choose a topic
        // through the existing attention policy and probe the least certain skill.
        let mut candidates = Vec::new();
        let mut keys = Vec::new();
        let names: Vec<_> = self.graph.parents.iter().collect();
        let skills: Vec<_> = self.graph.skills.iter().collect();
        let total = names.len() * skills.len();
        if total == 0 {
            return Ok(Response::NoCandidate);
        }
        let mut options = std::collections::BTreeMap::new();
        // Advance the scan across calls even if this slice is fully answered.
        for _ in 0..total.min(MAX_PROBES) {
            self.cursor %= total;
            let (name, parents) = names[self.cursor % names.len()];
            let skill = skills[self.cursor / names.len()];
            self.cursor += 1;
            let Some(link) = parents
                .iter()
                .map(|p| Claim::membership(name, p))
                .find(|c| positive_edge(&self.brain, c).is_some())
            else {
                continue;
            };
            let c = Claim {
                subject: name.clone(),
                relation: Relation::Can,
                object: skill.clone(),
            };
            if self.graph.answer(&self.brain, &c).verdict != Verdict::Unknown {
                continue;
            }
            let x = self.features(&c);
            let certainty = self.brain.predict(&x)?.abs();
            let key = link.key();
            if options.get(&key).is_none_or(|(v, _)| certainty < *v) {
                options.insert(key, (certainty, c));
            }
        }
        for (key, (_, c)) in options {
            keys.push(key);
            candidates.push(c);
        }
        if candidates.is_empty() {
            return Ok(Response::NoCandidate);
        }
        let topics: Vec<_> = keys.iter().map(String::as_str).collect();
        let i = self
            .brain
            .choose(&topics)
            .expect("bounded nonempty topics")
            .position;
        let c = candidates.swap_remove(i);
        self.pending = Some(c.clone());
        Ok(Response::Prompt(c))
    }

    pub fn respond(&mut self, line: &str) -> Result<Response, Error> {
        if self.closed {
            return Err(Error::Closed);
        }
        let pending = self.pending.take();
        match parser::parse(line)? {
            Input::Source(name) => {
                self.source = name.clone();
                Ok(Response::Source(name))
            }
            Input::Help => Ok(Response::Help),
            Input::Tell(c, positive, fix) => self.teach(c, positive, fix),
            Input::Reply(yes) => self.teach(pending.ok_or(Error::NoQuestion)?, yes, false),
            Input::Next => self.next_question(),
            Input::Describe(name) => {
                let classes = self.graph.parents.get(&name);
                let queries = classes
                    .into_iter()
                    .flatten()
                    .map(|p| Claim::membership(&name, p))
                    .chain(self.graph.skills.iter().map(|s| Claim {
                        subject: name.clone(),
                        relation: Relation::Can,
                        object: s.clone(),
                    }));
                let truncated =
                    classes.map_or(0, |p| p.len()) + self.graph.skills.len() > MAX_PROBES;
                let answers = queries
                    .take(MAX_PROBES)
                    .map(|c| self.graph.answer(&self.brain, &c))
                    .filter(|a| a.verdict != Verdict::Unknown)
                    .collect();
                Ok(Response::Summary { answers, truncated })
            }
            Input::Ask(c) => Ok(Response::Answer(self.graph.answer(&self.brain, &c))),
            Input::Guess(c) => {
                let a = self.graph.answer(&self.brain, &c);
                if a.verdict == Verdict::Unknown
                    && self.graph.skills.contains(&c.object)
                    && self.graph.parents.contains_key(&c.subject)
                {
                    let (yes, no) = self.peers(&c);
                    Ok(Response::Guess {
                        score: self.predict(&c)?,
                        yes,
                        no,
                    })
                } else {
                    Ok(Response::Answer(a))
                }
            }
        }
    }
}
