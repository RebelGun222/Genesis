//! Discrete empirical dynamics. Simulated outcomes never enter episode memory.
use crate::plasticity::{Change, Routes};
use crate::{Brain, BrainReport, InputError};
use std::collections::{BTreeMap, VecDeque};

pub const STATES: u8 = 128;
pub const ACTIONS: u8 = 8;
pub const DIM: usize = STATES as usize + ACTIONS as usize;
pub const HISTORY: usize = 32;
pub const MAX_DEPTH: u8 = 8;
pub const MAX_WORK: usize = MAX_DEPTH as usize * STATES as usize * ACTIONS as usize * HISTORY;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Transition {
    pub state: u8,
    pub action: u8,
    pub next: u8,
    pub reward: f32,
    pub terminal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WorldError {
    #[error("state must be 0..127 and action 0..7")]
    Index,
    #[error("reward must be finite and in [-1,1]")]
    Reward,
    #[error(transparent)]
    Input(#[from] InputError),
    #[error("depth must be 1..8 and work 1..262144")]
    Budget,
    #[error("planning budget exhausted after {0} evaluations")]
    Exhausted(usize),
    #[error("no observed action here")]
    Unknown,
    #[error("no observed route within the horizon")]
    Unreachable,
    #[error("provide at most 8 distinct actions")]
    Actions,
}

pub(crate) fn topic(s: u8, a: u8) -> String {
    format!("world/{s}/{a}")
}

impl Transition {
    pub fn validate(self) -> Result<(), WorldError> {
        if self.state >= STATES || self.next >= STATES || self.action >= ACTIONS {
            return Err(WorldError::Index);
        }
        if !(-1.0..=1.0).contains(&self.reward) {
            return Err(WorldError::Reward);
        }
        Ok(())
    }
    pub(crate) fn input(self) -> [f32; DIM] {
        let mut x = [0.; DIM];
        x[self.state as usize] = 1.;
        x[STATES as usize + self.action as usize] = 1.;
        x
    }
}

#[derive(Debug)]
pub struct Reflection {
    pub episode: BrainReport,
    pub predicted_reward: Option<f64>,
    pub outcome_probability: Option<f64>,
    /// Adaptive forecast before this measurement, and structural change after it.
    pub adaptive_reward: Option<f64>,
    pub adaptive_probability: Option<f64>,
    pub change: Change,
}

#[derive(Default)]
pub struct World {
    pub(crate) routes: Routes,
    samples: BTreeMap<(u8, u8), VecDeque<Transition>>,
    pub(crate) recent: BTreeMap<usize, Transition>,
    pub(crate) pending: Option<(usize, Transition)>,
}

impl Brain {
    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn learn_transition(&mut self, step: Transition) -> Result<Reflection, WorldError> {
        step.validate()?;
        let past = self.world.samples.get(&(step.state, step.action));
        let estimate = |xs: &VecDeque<Transition>, n: usize| {
            let recent = xs.iter().skip(xs.len() - n);
            let reward = recent.clone().map(|x| f64::from(x.reward)).sum::<f64>();
            let hits = recent
                .filter(|x| (x.next, x.terminal) == (step.next, step.terminal))
                .count();
            (Some(reward / n as f64), Some(hits as f64 / n as f64))
        };
        let baseline = past.map_or((None, None), |xs| estimate(xs, xs.len()));
        let (predicted_reward, outcome_probability) = baseline;
        let (adaptive_reward, adaptive_probability) =
            match (past, self.world.branches().get(&(step.state, step.action))) {
                (Some(xs), Some(branch)) => estimate(xs, branch.support),
                _ => baseline,
            };
        let slot = self.memory.total();
        let episode =
            self.try_experience(&topic(step.state, step.action), &step.input(), step.reward)?;
        let change = self.world.record(slot, step);
        if self.memory.dirty.is_some() {
            self.world.pending = Some((slot, step))
        }
        Ok(Reflection {
            episode,
            predicted_reward,
            outcome_probability,
            adaptive_reward,
            adaptive_probability,
            change,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Goal {
    Return,
    Reach(u8),
}

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub depth: u8,
    pub work: usize,
}
impl Default for Budget {
    fn default() -> Self {
        Self {
            depth: 4,
            work: 8192,
        }
    }
}
impl Budget {
    pub fn validate(self) -> Result<(), WorldError> {
        if !(1..=MAX_DEPTH).contains(&self.depth) || !(1..=MAX_WORK).contains(&self.work) {
            return Err(WorldError::Budget);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alternative {
    pub action: u8,
    pub score: f64,
    pub samples: usize,
    /// Expected unused horizon on success (zero on failure or for Return).
    pub earliness: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub action: Option<u8>,
    pub value: f64,
    pub alternatives: Vec<Alternative>,
    pub evaluations: usize,
}

impl World {
    pub fn last(&self) -> Option<Transition> {
        self.recent.last_key_value().map(|(_, t)| *t)
    }
    pub(crate) fn record(&mut self, slot: usize, step: Transition) -> Change {
        // A per-pair tail of HISTORY samples contains every transition in
        // the global tail of the same length, even on out-of-order restoration.
        self.recent.insert(slot, step);
        if self.recent.len() > HISTORY {
            self.recent.pop_first();
        }
        let xs = self
            .samples
            .entry((step.state, step.action))
            .or_insert_with(|| VecDeque::with_capacity(HISTORY));
        if xs.len() == HISTORY {
            xs.pop_front();
        }
        xs.push_back(step);
        self.routes.update((step.state, step.action), xs)
    }

    pub fn plan(&self, start: u8, goal: Goal, budget: Budget) -> Result<Plan, WorldError> {
        self.search(start, goal, budget, u8::MAX, false)
    }

    /// Same horizon and work accounting as plan, using temporary branches.
    pub fn adaptive_plan(&self, start: u8, goal: Goal, budget: Budget) -> Result<Plan, WorldError> {
        self.search(start, goal, budget, u8::MAX, true)
    }

    pub(crate) fn search(
        &self,
        start: u8,
        goal: Goal,
        budget: Budget,
        mask: u8,
        adaptive: bool,
    ) -> Result<Plan, WorldError> {
        budget.validate()?;
        if start >= STATES || matches!(goal,Goal::Reach(s) if s>=STATES) {
            return Err(WorldError::Index);
        }
        if goal == Goal::Reach(start) {
            return Ok(Plan {
                action: None,
                value: 1.,
                alternatives: vec![],
                evaluations: 0,
            });
        }
        let mut search = Search {
            adaptive,
            goal,
            work: budget.work,
            used: 0,
            memo: BTreeMap::new(),
        };
        let alternatives = search.actions(self, start, budget.depth, mask)?;
        let best = best(&alternatives).ok_or(WorldError::Unknown)?;
        if matches!(goal, Goal::Reach(_)) && best.score == 0. {
            return Err(WorldError::Unreachable);
        }
        Ok(Plan {
            action: Some(best.action),
            value: best.score,
            alternatives,
            evaluations: search.used,
        })
    }
}

fn best(actions: &[Alternative]) -> Option<Alternative> {
    // Ordered actions give deterministic tie breaking.
    actions.iter().copied().reduce(|a, b| {
        if (b.score, b.earliness) > (a.score, a.earliness) {
            b
        } else {
            a
        }
    })
}

struct Search {
    adaptive: bool,
    goal: Goal,
    work: usize,
    used: usize,
    memo: BTreeMap<(u8, u8), (f64, f64)>,
}
impl Search {
    fn actions(
        &mut self,
        world: &World,
        state: u8,
        depth: u8,
        mask: u8,
    ) -> Result<Vec<Alternative>, WorldError> {
        let mut values = vec![];
        for (&(_, action), xs) in world.samples.range((state, 0)..=(state, ACTIONS - 1)) {
            if mask & (1 << action) == 0 {
                continue;
            }
            let mut sum = 0.;
            let mut early = 0.;
            let samples = if self.adaptive {
                world.routes.support((state, action), xs.len())
            } else {
                xs.len()
            };
            for x in xs.iter().skip(xs.len() - samples) {
                if self.used == self.work {
                    return Err(WorldError::Exhausted(self.used));
                }
                self.used += 1;
                let hit = self.goal == Goal::Reach(x.next);
                let (future, earliness) = if depth == 1 || x.terminal || hit {
                    (0., 0.)
                } else {
                    let key = (x.next, depth - 1);
                    if let Some(&v) = self.memo.get(&key) {
                        v
                    } else {
                        let options = self.actions(world, x.next, depth - 1, u8::MAX)?;
                        let v = best(&options).map_or((0., 0.), |a| (a.score, a.earliness));
                        self.memo.insert(key, v);
                        v
                    }
                };
                sum += match self.goal {
                    Goal::Return => f64::from(x.reward) + 0.95 * future,
                    Goal::Reach(_) => {
                        early += if hit { f64::from(depth - 1) } else { earliness };
                        if hit {
                            1.
                        } else {
                            future
                        }
                    }
                };
            }
            values.push(Alternative {
                action,
                score: sum / samples as f64,
                samples,
                earliness: early / samples as f64,
            });
        }
        Ok(values)
    }
}
