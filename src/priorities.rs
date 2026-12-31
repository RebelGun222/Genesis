//! Slow, signed prediction skill by observed topic, independent of drive replay.
use crate::Brain;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_PRIORITIES: usize = 256;
const RATE: f32 = 0.125;

#[derive(Clone, Copy, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct Priority {
    pub observations: usize,
    pub last_slot: usize,
    pub skill: f32,
}

impl Priority {
    pub fn multiplier(self) -> f32 {
        1. + 0.5 * self.skill
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Priorities(BTreeMap<usize, Priority>);

impl Priorities {
    pub(crate) fn update(&mut self, id: usize, slot: usize, y: f32, prediction: f32) {
        if self.0.len() == MAX_PRIORITIES && !self.0.contains_key(&id) {
            let oldest = *self.0.iter().min_by_key(|(_, p)| p.last_slot).unwrap().0;
            self.0.remove(&oldest);
        }
        let p = self.0.entry(id).or_default();
        // One gradient step towards the clipped improvement in squared loss
        // over a zero prediction. Measured *before* training on this label.
        let gain = (y * y - (y - prediction).powi(2)).clamp(-1., 1.);
        p.skill += RATE * (gain - p.skill);
        p.observations += 1;
        p.last_slot = slot;
    }

    pub(crate) fn valid(&self, n: usize, beliefs: usize) -> bool {
        self.0.len() <= MAX_PRIORITIES
            && self.0.iter().all(|(&id, p)| {
                id < beliefs
                    && p.last_slot < n
                    && p.observations > 0
                    && p.observations <= p.last_slot + 1
                    && (-1.0..=1.0).contains(&p.skill)
            })
    }
}

impl Brain {
    pub fn priority(&self, topic: &str) -> Option<Priority> {
        self.priorities
            .0
            .get(&self.knowledge().find(topic)?)
            .copied()
    }

    pub fn priorities(&self) -> impl Iterator<Item = (&str, Priority)> {
        self.priorities
            .0
            .iter()
            .map(|(&id, &p)| (self.knowledge().beliefs()[id].key.as_str(), p))
    }
}
