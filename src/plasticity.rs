//! Derived state only. The source of truth is the ordered tail of real transitions.
use crate::world::{Budget, Transition, World, WorldError, ACTIONS, STATES};
use std::collections::{BTreeMap, VecDeque};

pub const MAX_BRANCHES: usize = STATES as usize * ACTIONS as usize;
const MIN_SUPPORT: usize = 3;
const MIN_GAIN: f64 = 2.5;

/// A temporary child of one (state, action). Its edges are a view into the
/// parent's newest observations, never a second copy of the evidence.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Branch {
    pub support: usize,
    pub gain: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Change {
    Created,
    Retired,
    Unchanged,
}

#[derive(Default)]
pub(crate) struct Routes(BTreeMap<(u8, u8), Branch>);

impl Routes {
    pub(crate) fn update(&mut self, key: (u8, u8), xs: &VecDeque<Transition>) -> Change {
        match split(xs) {
            Some(b) if self.0.insert(key, b).is_none() => Change::Created,
            None if self.0.remove(&key).is_some() => Change::Retired,
            _ => Change::Unchanged,
        }
    }

    pub(crate) fn support(&self, key: (u8, u8), all: usize) -> usize {
        self.0.get(&key).map_or(all, |b| b.support)
    }
}

fn category(t: &Transition) -> usize {
    usize::from(t.next) * 2 + usize::from(t.terminal)
}

/// Maximize reduction in squared error of reward and one-hot (next, done).
/// Moving a sample changes just one bin. Maintain both squared norms and
/// their inner product, so all candidate boundaries cost two linear passes.
fn split(xs: &VecDeque<Transition>) -> Option<Branch> {
    if xs.len() < 2 * MIN_SUPPORT {
        return None;
    }
    let mut bins = [(0., 0.); 2 * STATES as usize];
    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
    let (mut left, mut right) = (0., 0.);
    for t in xs {
        let (a, _) = &mut bins[category(t)];
        aa += 2. * *a + 1.;
        *a += 1.;
        left += f64::from(t.reward);
    }
    let mut best = None;
    for (i, t) in xs.iter().rev().take(xs.len() - MIN_SUPPORT).enumerate() {
        let (a, b) = &mut bins[category(t)];
        aa += 1. - 2. * *a;
        bb += 1. + 2. * *b;
        ab += *a - *b - 1.;
        *a -= 1.;
        *b += 1.;
        left -= f64::from(t.reward);
        right += f64::from(t.reward);
        let support = i + 1;
        if support < MIN_SUPPORT {
            continue;
        }
        let m = (xs.len() - support) as f64;
        let n = support as f64;
        let outcome = aa / (m * m) + bb / (n * n) - 2. * ab / (m * n);
        let reward = (left / m - right / n).powi(2);
        let gain = 0.5 * m * n / (m + n) * (outcome + reward);
        if gain >= MIN_GAIN && best.is_none_or(|old: Branch| gain > old.gain) {
            best = Some(Branch { support, gain });
        }
    }
    best
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Regulation {
    /// EWMA of within-pair changes over the global measured tail.
    pub pressure: f64,
    pub comparisons: usize,
}

impl Regulation {
    pub fn regulate(self, mut budget: Budget) -> Result<Budget, WorldError> {
        budget.validate()?;
        if self.comparisons >= 4 && self.pressure >= 0.5 {
            budget.depth = budget.depth.min(2);
        }
        Ok(budget)
    }

    pub fn exploration_scale(self) -> f64 {
        1. - 0.75 * self.pressure
    }
}

impl World {
    pub fn branches(&self) -> &BTreeMap<(u8, u8), Branch> {
        &self.routes.0
    }

    pub fn regulation(&self) -> Regulation {
        let mut previous = BTreeMap::new();
        let mut state = Regulation::default();
        for t in self.recent.values() {
            if let Some(last) = previous.insert((t.state, t.action), t) {
                let change = if category(last) != category(t) {
                    1.
                } else {
                    (f64::from(last.reward) - f64::from(t.reward)).abs() / 2.
                };
                state.pressure += 0.25 * (change - state.pressure);
                state.comparisons += 1;
            }
        }
        state
    }
}
