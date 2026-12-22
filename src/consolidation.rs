//! Small, deterministic representatives of signed features, plus offline reviews.
use crate::{Episode, Outcome};

#[derive(Default, Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
struct Examples {
    first: Option<usize>,
    surprise: Option<(usize, f32)>,
    success: Option<usize>,
}

#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Index(Vec<Examples>);

pub(crate) fn key(i: usize, value: f32) -> usize {
    2 * i + usize::from(value.is_sign_negative())
}

impl Index {
    pub fn new(dim: usize) -> Self {
        Self(vec![Examples::default(); 2 * dim])
    }

    pub fn observe(&mut self, slot: usize, e: &Episode, cues: &[usize]) {
        for &i in cues {
            let item = &mut self.0[key(i, e.features[i])];
            item.first.get_or_insert(slot);
            if e.outcome == Outcome::Success {
                item.success = Some(slot);
            } else if item.surprise.is_none_or(|(_, score)| e.importance > score) {
                item.surprise = Some((slot, e.importance));
            }
        }
    }

    pub fn candidates(&self, cue: usize) -> impl Iterator<Item = usize> {
        let item = &self.0[cue];
        [item.first, item.surprise.map(|s| s.0), item.success]
            .into_iter()
            .flatten()
    }

    pub fn slots(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.0.len()).flat_map(|i| self.candidates(i))
    }

    pub fn valid(&self, dim: usize, count: usize) -> bool {
        self.0.len() == 2 * dim
            && self.slots().all(|slot| slot < count)
            && self
                .0
                .iter()
                .all(|item| item.surprise.is_none_or(|(_, v)| (0.0..=1.0).contains(&v)))
    }
}

/// A retrospective comparison, never independent evidence or a training sample.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Review {
    pub episode_id: u64,
    pub revision: i64,
    pub original_abs_error: f32,
    pub current_abs_error: f32,
    pub related_episode: Option<u64>,
}

pub(crate) fn similarity(x: &[f32], y: &[f32]) -> f32 {
    let (mut product, mut xx, mut yy) = (0., 0., 0.);
    for (a, b) in x.iter().zip(y) {
        product += a * b;
        xx += a * a;
        yy += b * b;
    }
    let scale = (xx * yy).sqrt();
    if scale <= f32::EPSILON {
        0.
    } else {
        (product / scale).clamp(-1., 1.)
    }
}
