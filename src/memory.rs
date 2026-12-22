//! Episodic storage with accessibility decay. Decay never deletes source records.

use std::collections::{BTreeMap, BTreeSet};

pub const WINDOW: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    Success,
    Failure,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Episode {
    pub id: u64,
    pub event: String,
    pub belief_id: Option<usize>,
    pub hypotheses: Vec<usize>,
    pub features: Vec<f32>,
    pub expectation: f32,
    pub observation: f32,
    pub outcome: Outcome,
    pub importance: f32,
    pub repetitions: u32,
    pub last_access_tick: u64,
}

#[derive(Debug, Default)]
pub struct Memory {
    pub(crate) episodes: Vec<Episode>,
    pub(crate) dirty: Option<BTreeSet<usize>>,
    // Slots in SQLite are absolute, even as the active window advances.
    pub(crate) bounded: bool,
    pub(crate) base: usize,
    pub(crate) pinned: BTreeMap<usize, Episode>,
    tick: u64,
}

impl Memory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(
        &mut self,
        event: impl Into<String>,
        features: Vec<f32>,
        expectation: f32,
        observation: f32,
        outcome: Outcome,
    ) -> u64 {
        self.tick += 1;
        let id = self.tick;
        if let Some(dirty) = self.dirty.as_mut() {
            dirty.insert(self.base + self.episodes.len());
        }
        self.episodes.push(Episode {
            id,
            event: event.into(),
            features,
            expectation,
            observation,
            outcome,
            belief_id: None,
            hypotheses: Vec::new(),
            importance: (observation - expectation).abs().clamp(0.0, 1.0),
            repetitions: 1,
            last_access_tick: self.tick,
        });
        id
    }

    pub(crate) fn annotate_last(&mut self, belief_id: usize, hypotheses: &[usize]) {
        let event = self.episodes.last_mut().expect("record before annotating");
        event.belief_id = Some(belief_id);
        event.hypotheses.extend_from_slice(hypotheses);
    }

    pub fn advance(&mut self, ticks: u64) {
        self.tick = self.tick.saturating_add(ticks);
    }

    pub fn accessibility(&self, episode: &Episode) -> f32 {
        let age = self.tick.saturating_sub(episode.last_access_tick) as f32;
        let stability = 10.0 * (episode.repetitions as f32).sqrt();
        let retention = (-age / stability).exp();
        let priority = 0.4 + 0.6 * episode.importance;
        (retention * priority).clamp(0.0, 1.0)
    }

    pub fn retrieve(&mut self, id: u64) -> Option<&Episode> {
        let slot = self
            .episodes
            .binary_search_by_key(&id, |e| e.id)
            .ok()
            .map(|i| self.base + i)
            .or_else(|| {
                self.pinned
                    .iter()
                    .find(|(_, e)| e.id == id)
                    .map(|(&s, _)| s)
            })?;
        Some(self.rehearse(slot))
    }

    pub(crate) fn rehearse(&mut self, index: usize) -> &Episode {
        self.tick += 1;
        if let Some(dirty) = self.dirty.as_mut() {
            dirty.insert(index);
        }
        let episode = if index < self.base {
            self.pinned
                .get_mut(&index)
                .expect("recalled slot is resident")
        } else {
            &mut self.episodes[index - self.base]
        };
        episode.repetitions = episode.repetitions.saturating_add(1);
        episode.last_access_tick = self.tick;
        episode
    }

    pub fn total(&self) -> usize {
        self.base + self.episodes.len()
    }

    pub fn resident(&self) -> usize {
        self.episodes.len() + self.pinned.len()
    }

    pub(crate) fn at(&self, slot: usize) -> Option<&Episode> {
        if slot < self.base {
            self.pinned.get(&slot)
        } else {
            self.episodes.get(slot - self.base)
        }
    }

    pub(crate) fn trim(&mut self, keep: &BTreeSet<usize>) {
        self.pinned.retain(|slot, _| keep.contains(slot));
        let drop_count = self.episodes.len().saturating_sub(WINDOW);
        for (offset, e) in self.episodes.drain(..drop_count).enumerate() {
            let slot = self.base + offset;
            if keep.contains(&slot) {
                self.pinned.insert(slot, e);
            }
        }
        self.base += drop_count;
        // A legacy archive should not leave a large allocation behind.
        if self.episodes.capacity() > 4 * WINDOW {
            self.episodes.shrink_to(WINDOW * 2);
        }
    }

    /// Chronological window in active mode. For the entire history use storage::load.
    pub fn episodes(&self) -> &[Episode] {
        &self.episodes
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decay_does_not_erase_events() {
        let mut mem = Memory::new();
        let id = mem.record("first", vec![0.1], 0.0, 1.0, Outcome::Success);
        let initial = mem.accessibility(&mem.episodes()[0]);
        mem.advance(200);
        let faded = mem.accessibility(&mem.episodes()[0]);
        assert!(faded < initial);
        assert_eq!(mem.episodes().len(), 1);
        assert!(mem.retrieve(id).is_some());
        assert!(mem.accessibility(&mem.episodes()[0]) > faded);
    }
    #[test]
    fn repetition_reinforces_retrieval() {
        let mut mem = Memory::new();
        let id = mem.record("test", vec![1.0], 0.0, 1.0, Outcome::Unknown);
        mem.advance(30);
        let before = mem.accessibility(&mem.episodes()[0]);
        mem.retrieve(id);
        assert!(mem.accessibility(&mem.episodes()[0]) > before);
    }
}
