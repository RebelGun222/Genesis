use super::{Claim, Relation};
use crate::Brain;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_HOPS: usize = 6;
pub const MAX_VISITS: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Yes,
    No,
    Conflict,
    Unknown,
    Limit,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Step {
    pub claim: Claim,
    pub positive: bool,
    pub source: String,
}
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Answer {
    pub verdict: Verdict,
    pub proofs: Vec<Vec<Step>>,
    pub visits: usize,
}

#[derive(Default)]
pub(super) struct Graph {
    pub parents: BTreeMap<String, BTreeSet<String>>,
    pub skills: BTreeSet<String>,
    pub count: usize,
}

impl Graph {
    pub fn insert(&mut self, c: &Claim) {
        self.count += 1;
        match c.relation {
            Relation::Is => {
                self.parents
                    .entry(c.subject.clone())
                    .or_default()
                    .insert(c.object.clone());
            }
            Relation::Can => {
                self.skills.insert(c.object.clone());
            }
        }
    }

    // Only observed edges with uncontested positive support transmit properties.
    // Evaluate a whole level before returning, so ordering cannot hide conflicts.
    pub fn answer(&self, brain: &Brain, c: &Claim) -> Answer {
        let mut result = Answer {
            verdict: Verdict::Unknown,
            proofs: vec![],
            visits: 0,
        };
        let mut visited = BTreeSet::from([c.subject.clone()]);
        let mut level = vec![(c.subject.clone(), Vec::<Step>::new())];
        for depth in 0..=MAX_HOPS {
            let mut proof: [Option<Vec<Step>>; 2] = [None, None];
            for (name, path) in &level {
                if result.visits == MAX_VISITS {
                    result.verdict = Verdict::Limit;
                    return result;
                }
                result.visits += 1;
                let query = Claim {
                    subject: name.clone(),
                    ..c.clone()
                };
                for step in evidence(brain, &query) {
                    let i = usize::from(step.positive);
                    if proof[i].is_none() {
                        let mut trace = path.clone();
                        trace.push(step);
                        proof[i] = Some(trace);
                    }
                }
            }
            result.verdict = match &proof {
                [Some(_), Some(_)] => Verdict::Conflict,
                [None, Some(_)] => Verdict::Yes,
                [Some(_), None] => Verdict::No,
                _ => Verdict::Unknown,
            };
            if result.verdict != Verdict::Unknown {
                result.proofs = proof.into_iter().flatten().collect();
                return result;
            }
            let mut next = Vec::new();
            for (name, path) in level {
                for parent in self.parents.get(&name).into_iter().flatten() {
                    if result.visits == MAX_VISITS {
                        result.verdict = Verdict::Limit;
                        return result;
                    }
                    result.visits += 1;
                    if visited.contains(parent) {
                        continue;
                    }
                    // A direct exception also blocks a roundabout route into
                    // the very same class through a different parent.
                    if depth > 0
                        && evidence(brain, &Claim::membership(&c.subject, parent))
                            .iter()
                            .any(|e| !e.positive)
                    {
                        continue;
                    }
                    let link = Claim::membership(&name, parent);
                    if let Some(edge) = positive_edge(brain, &link) {
                        if depth == MAX_HOPS {
                            result.verdict = Verdict::Limit;
                            return result;
                        }
                        visited.insert(parent.clone());
                        let mut trace = path.clone();
                        trace.push(edge);
                        next.push((parent.clone(), trace));
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            level = next;
        }
        result
    }
}

pub(super) fn evidence(brain: &Brain, c: &Claim) -> Vec<Step> {
    let Some(b) = brain.knowledge().find(&c.key()) else {
        return vec![];
    };
    brain.knowledge().beliefs()[b]
        .evidence
        .iter()
        .map(|(source, v)| Step {
            claim: c.clone(),
            positive: *v > 0.,
            source: source.clone(),
        })
        .collect()
}

pub(super) fn positive_edge(brain: &Brain, c: &Claim) -> Option<Step> {
    let edges = evidence(brain, c);
    if edges.iter().any(|e| !e.positive) {
        None
    } else {
        edges.into_iter().next()
    }
}
