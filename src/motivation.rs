//! A causal task scheduler with short-term drives and persistent priorities. No labels are accepted at selection time.
use crate::{consolidation::similarity, memory::WINDOW, Brain, Episode, Outcome};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_TOPICS: usize = 32;
const MAX_SOURCE_SIGNALS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Drive {
    Curiosity,
    Uncertainty,
    Contradiction,
    Unfinished,
}

const DRIVES: [Drive; 4] = [
    Drive::Curiosity,
    Drive::Uncertainty,
    Drive::Contradiction,
    Drive::Unfinished,
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub topic: String,
    pub position: usize,
    pub drive: Drive,
    /// In Drive declaration order. These are selection scores, not truth probabilities.
    pub scores: [f32; 4],
    pub gates: [f32; 4],
    pub overdue: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ChoiceError {
    #[error("provide between 1 and 32 topics")]
    Size,
    #[error("empty topic")]
    Empty,
}

/// A candidate disagreement. Similar inputs may legitimately have different outcomes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Audit {
    pub revision: i64,
    pub choice: Choice,
    pub episode: u64,
    pub counterexample: Option<u64>,
    pub gap: f32,
}

#[derive(Default)]
struct History<'a> {
    last: Option<&'a Episode>,
    seen: usize,
    position: usize,
    error: f32,
    reversal: f32,
    unresolved: f32,
    progress: f32,
}

impl<'a> History<'a> {
    fn features(&self) -> [f32; 6] {
        [
            1.,
            1. / (1. + self.seen as f32).sqrt(),
            self.error,
            self.reversal,
            self.unresolved,
            self.progress,
        ]
    }

    fn observe(&mut self, step: usize, e: &'a Episode, heads: &mut Heads) {
        let err = (e.observation - e.expectation).abs().min(1.);
        if let Some(old) = self.last {
            let sim = similarity(&old.features, &e.features);
            let flip = f32::from(sim >= 0.9 && old.observation * e.observation < -0.04);
            let gain = ((old.observation - old.expectation).abs().min(1.) - err).max(0.);
            let novelty = (1. - sim).clamp(0., 1.);
            // Only features computed before this observation can train the gates.
            heads.update(self.features(), [novelty, err, flip, gain]);
            self.reversal = 0.65 * self.reversal + 0.35 * flip;
            self.progress = 0.6 * self.progress + 0.4 * gain;
        }
        self.error = if self.last.is_none() {
            err
        } else {
            0.5 * (self.error + err)
        };
        self.unresolved = if e.outcome == Outcome::Failure {
            1.
        } else {
            0.
        };
        self.seen += 1;
        self.position = step;
        self.last = Some(e);
    }
}

// Four independent sigmoid units, each trained on its own soft target.
#[derive(Default)]
struct Heads([[f32; 6]; 4]);

impl Heads {
    fn predict(&self, x: [f32; 6]) -> [f32; 4] {
        self.0.map(|row| {
            let z: f32 = row.into_iter().zip(x).map(|(w, v)| w * v).sum();
            1. / (1. + (-z).exp())
        })
    }

    fn update(&mut self, x: [f32; 6], y: [f32; 4]) {
        let p = self.predict(x);
        for (i, row) in self.0.iter_mut().enumerate() {
            for (w, v) in row.iter_mut().zip(x) {
                *w += 0.12 * (y[i] - p[i]) * v;
            }
        }
    }
}

impl Brain {
    /// Compare event keys without advancing the clock, writing evidence or training
    /// the predictor. Replaying a fixed suffix makes decisions restart-stable.
    pub fn choose(&self, topics: &[&str]) -> Result<Choice, ChoiceError> {
        self.select(topics, true, true)
    }

    /// Control from PR #4. Replay the same four heads without persistent skill.
    pub fn choose_window(&self, topics: &[&str]) -> Result<Choice, ChoiceError> {
        self.select(topics, true, false)
    }

    /// Experimental control with the same drives but constant gate values.
    pub fn choose_fixed(&self, topics: &[&str]) -> Result<Choice, ChoiceError> {
        self.select(topics, false, false)
    }

    fn select(
        &self,
        topics: &[&str],
        adaptive: bool,
        persistent: bool,
    ) -> Result<Choice, ChoiceError> {
        if topics.is_empty() || topics.len() > MAX_TOPICS {
            return Err(ChoiceError::Size);
        }
        if topics.iter().any(|name| name.trim().is_empty()) {
            return Err(ChoiceError::Empty);
        }
        let episodes = self.memory().episodes();
        let tail = &episodes[episodes.len().saturating_sub(WINDOW)..];
        let mut history = BTreeMap::<&str, History>::new();
        let mut heads = Heads::default();
        for (step, e) in tail.iter().enumerate() {
            history
                .entry(&e.event)
                .or_default()
                .observe(step, e, &mut heads);
        }
        let empty = History::default();
        let mut winner = None;
        let mut best = (0, -1.0_f32);
        for (position, &topic) in topics.iter().enumerate() {
            let h = history.get(topic).unwrap_or(&empty);
            let gates = if adaptive {
                heads.predict(h.features())
            } else {
                [0.5; 4]
            };
            let belief = self
                .knowledge()
                .find(topic)
                .map(|i| &self.knowledge().beliefs()[i]);
            let (mut positive, mut negative) = (0f32, 0f32);
            if let Some(b) = belief {
                for &v in b.evidence.values().take(MAX_SOURCE_SIGNALS) {
                    positive = positive.max(v);
                    negative = negative.max(-v);
                }
            }
            let conflict = positive.min(negative);
            let age = h.last.map_or(WINDOW + 1, |_| tail.len() - 1 - h.position);
            let overdue = age >= MAX_TOPICS;
            let freshness = if age == 0 && topics.iter().any(|&s| s != topic) {
                0.
            } else {
                1.
            };
            // Repeated reversals with no reduction in error get a smaller budget.
            let stability = (1. - h.reversal * (1. - h.progress)).max(0.15);
            let curiosity = if h.last.is_none() && belief.is_none() {
                1.
            } else {
                0.45 * h.features()[1]
            };
            let raw = [
                curiosity,
                h.error * stability,
                conflict.max(h.reversal * stability),
                h.unresolved * (0.5 + h.progress) * stability,
            ];
            let factor = if persistent {
                self.priority(topic).unwrap_or_default().multiplier()
            } else {
                1.
            };
            let scores = std::array::from_fn(|i| raw[i] * (0.5 + gates[i]) * freshness * factor);
            let mut primary = 0;
            for i in 1..4 {
                if scores[i] > scores[primary] {
                    primary = i;
                }
            }
            // Force service for old topics, otherwise let the strongest drive win.
            let rank = (if overdue { age } else { 0 }, scores[primary]);
            if rank > best {
                best = rank;
                winner = Some(Choice {
                    topic: topic.to_owned(),
                    position,
                    drive: DRIVES[primary],
                    scores,
                    gates,
                    overdue,
                });
            }
        }
        Ok(winner.expect("nonempty topics and finite scores"))
    }

    /// Build a shortlist from recent events, including no synthetic observations.
    pub fn focus(&self) -> Option<Choice> {
        let mut names = Vec::new();
        for e in self.memory().episodes().iter().rev().take(WINDOW) {
            let name = e.event.as_str();
            if !name.trim().is_empty() && !names.contains(&name) {
                names.push(name);
                if names.len() == MAX_TOPICS {
                    break;
                }
            }
        }
        self.choose(&names).ok()
    }

    pub(crate) fn audit(&self, batch: &[Episode], revision: i64) -> Option<Audit> {
        let topics: Vec<_> = batch
            .iter()
            .filter(|e| !e.event.trim().is_empty())
            .map(|e| e.event.as_str())
            .collect();
        let choice = self.choose(&topics).ok()?;
        let source = batch.iter().find(|e| e.event == choice.topic)?;
        let mut report = Audit {
            revision,
            choice,
            episode: source.id,
            counterexample: None,
            gap: 0.,
        };
        for other in batch
            .iter()
            .chain(self.memory().episodes().iter().rev().take(WINDOW))
        {
            let gap = (other.observation - source.observation).abs();
            if other.id != source.id
                && gap >= 0.5
                && gap > report.gap
                && similarity(&source.features, &other.features) >= 0.9
            {
                report.gap = gap;
                report.counterexample = Some(other.id);
            }
        }
        Some(report)
    }
}

#[derive(Debug, Default, Clone)]
struct TaskHistory {
    fast: f64,
    slow: f64,
    visits: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub id: u64,
    pub uncertainty: f64,
    pub contradiction: f64,
    pub unfinished: f64,
    pub cost: f64,
}

#[derive(Debug, Default)]
pub struct Motivation {
    history: BTreeMap<u64, TaskHistory>,
}

impl Motivation {
    /// Record a measured prediction loss, not a self-reported reward.
    pub fn observe(&mut self, id: u64, loss: f64) {
        if !loss.is_finite() || !(0.0..=1.0).contains(&loss) {
            return;
        }
        let h = self.history.entry(id).or_default();
        if h.visits == 0 {
            h.fast = loss;
            h.slow = loss;
        } else {
            h.fast += 0.3 * (loss - h.fast);
            h.slow += 0.05 * (loss - h.slow);
        }
        h.visits = h.visits.saturating_add(1);
    }

    pub fn progress(&self, id: u64) -> f64 {
        self.history
            .get(&id)
            .map_or(0.0, |h| (h.slow - h.fast).max(0.0))
    }

    pub fn select(&self, candidates: &[Candidate], budget: f64) -> Option<u64> {
        if !budget.is_finite() || budget <= 0.0 {
            return None;
        }
        candidates
            .iter()
            .filter(|c| {
                c.cost.is_finite()
                    && c.cost > 0.0
                    && c.cost <= budget
                    && [c.uncertainty, c.contradiction, c.unfinished]
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            })
            .map(|c| {
                let visits = self.history.get(&c.id).map_or(0, |h| h.visits);
                let exploration = 0.2 / (1.0 + visits as f64).sqrt();
                let score = (2.0 * self.progress(c.id)
                    + exploration * c.uncertainty
                    + 0.3 * c.contradiction
                    + 0.2 * c.unfinished)
                    / c.cost.sqrt();
                (c.id, score)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(id, _)| id)
    }
}

#[cfg(test)]
mod learning_progress_tests {
    use super::*;

    fn candidate(id: u64, cost: f64) -> Candidate {
        Candidate {
            id,
            uncertainty: 1.0,
            contradiction: 0.0,
            unfinished: 0.0,
            cost,
        }
    }

    #[test]
    fn improvement_beats_constant_error() {
        let mut m = Motivation::default();
        for i in 0..20 {
            m.observe(1, 0.8);
            m.observe(2, 0.8 - f64::from(i) * 0.04);
        }
        assert_eq!(m.progress(1), 0.0);
        assert!(m.progress(2) > 0.0);
        assert_eq!(
            m.select(&[candidate(1, 1.0), candidate(2, 1.0)], 1.0),
            Some(2)
        );
    }

    #[test]
    fn respects_budget_and_invalid_inputs() {
        let m = Motivation::default();
        assert_eq!(
            m.select(&[candidate(1, 2.0), candidate(2, 1.0)], 1.0),
            Some(2)
        );
        assert_eq!(m.select(&[candidate(1, f64::NAN)], 1.0), None);
    }
}
