use crate::association::Network;
use crate::consolidation::{key, similarity, Index, Review};
use crate::delta::{salient, Predictor, Readout};
use crate::knowledge::{Knowledge, Origin};
use crate::memory::{Episode, WINDOW};
use crate::memory::{Memory, Outcome};
use crate::regions::{RegionId, Signal};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub struct BrainReport {
    pub episode_id: u64,
    pub belief_id: usize,
    pub hypotheses: Vec<usize>,
    pub recalled: Option<u64>,
    pub prediction: f32,
    pub observation: f32,
    pub error: f32,
    pub estimated_error: f32,
    pub context_weight: f32,
    /// Signed surprise relative to the predicted residual.
    pub reflection: f32,
    pub signals: Vec<Signal>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InputError {
    #[error("unexpected input dimension")]
    Dimension,
    #[error("inputs and target must be finite")]
    NonFinite,
    #[error("inputs and target must be in [-1, 1]")]
    OutsideUnitRange,
}

fn validate(values: &[f32]) -> Result<(), InputError> {
    for &value in values {
        if !value.is_finite() {
            return Err(InputError::NonFinite);
        }
        if value.abs() > 1.0 {
            return Err(InputError::OutsideUnitRange);
        }
    }
    Ok(())
}

// Keep the binary checkpoint private. A complete Brain also requires the
// separately indexed records and initialized prediction buffers.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Model {
    predictor: Predictor,
    associations: Network,
    /// Most recent episode slot per salient feature. Never scan the archive on a read.
    recent: Vec<Option<usize>>,
}

pub struct Brain {
    pub(crate) priorities: crate::priorities::Priorities,
    pub(crate) world: crate::world::World,
    pub(crate) model: Model,
    pub(crate) index: Index,
    pub(crate) memory: Memory,
    pub(crate) knowledge: Knowledge,
}

struct Probe {
    forecast: Readout,
    spread: Vec<f32>,
    cues: Vec<usize>,
    recalled: Option<usize>,
}

impl Brain {
    pub fn new(dimension: usize) -> Self {
        assert!(dimension > 0);
        Self {
            priorities: Default::default(),
            index: Index::new(dimension),
            world: Default::default(),
            model: Model {
                predictor: Predictor::new(dimension),
                associations: Network::new(dimension),
                recent: vec![None; dimension],
            },
            memory: Memory::new(),
            knowledge: Knowledge::default(),
        }
    }

    pub fn dimension(&self) -> usize {
        self.model.recent.len()
    }

    pub(crate) fn restore_core(&mut self) -> bool {
        let dim = self.dimension();
        dim > 0 && self.model.predictor.restore_buffers(dim) && self.model.associations.valid(dim)
    }

    pub(crate) fn pinned_slots(&self) -> BTreeSet<usize> {
        self.model
            .recent
            .iter()
            .flatten()
            .copied()
            .chain(self.index.slots())
            .collect()
    }

    pub(crate) fn recent(&self) -> &[Option<usize>] {
        &self.model.recent
    }

    pub(crate) fn trim(&mut self) {
        if self.memory.episodes().len() > WINDOW {
            self.memory.trim(&self.pinned_slots());
        }
    }

    pub fn memory(&self) -> &Memory {
        &self.memory
    }
    pub fn associations(&self) -> &Network {
        &self.model.associations
    }
    pub fn knowledge(&self) -> &Knowledge {
        &self.knowledge
    }
    pub fn knowledge_mut(&mut self) -> &mut Knowledge {
        &mut self.knowledge
    }

    fn recall(&self, input: &[f32], cues: &[usize], exclude: Option<&str>) -> (Option<usize>, f32) {
        let mut best = 0.;
        let mut recalled = (None, 0.);
        // Prefer normal short-term recall. On a miss, the first example, largest
        // surprise and latest success offer independent routes back to older data.
        for deep in [false, true] {
            for &i in cues {
                let latest = self.model.recent[i].filter(|_| !deep);
                let anchors = self.index.candidates(key(i, input[i])).filter(|_| deep);
                for slot in latest.into_iter().chain(anchors) {
                    let Some(episode) = self.memory.at(slot) else {
                        continue;
                    };
                    if exclude == Some(episode.event.as_str()) {
                        continue;
                    }
                    let sim = similarity(input, &episode.features);
                    if sim < if deep { 0.75 } else { 0.6 } {
                        continue;
                    }
                    let trust = episode
                        .belief_id
                        .map_or(1.0, |id| 2. * self.knowledge.beliefs()[id].confidence);
                    let mut access = self.memory.accessibility(episode);
                    if sim >= 0.75 && self.memory.total() - slot > WINDOW {
                        // Recognition by a strong cue survives even after passive decay.
                        access = access.max(0.1 * (0.4 + 0.6 * episode.importance));
                    }
                    let relevance = sim * access * trust;
                    if relevance > best {
                        best = relevance;
                        recalled = (Some(slot), episode.observation * relevance);
                    }
                }
            }
            if recalled.0.is_some() {
                break;
            }
        }
        recalled
    }

    /// Re-evaluate without training, rehearsal, or using the same event as its own cue.
    pub(crate) fn review(&mut self, e: &Episode, revision: i64) -> Review {
        let cues = salient(&e.features);
        let spread = self.model.associations.spread(&e.features, &cues);
        let (_, value) = self.recall(&e.features, &cues, Some(&e.event));
        let current = self
            .model
            .predictor
            .read(&e.features, &cues, &spread, value);
        Review {
            episode_id: e.id,
            revision,
            original_abs_error: (e.observation - e.expectation).abs(),
            current_abs_error: (e.observation - current.value).abs(),
            related_episode: None,
        }
    }

    fn probe(&mut self, sensory: &[f32]) -> Result<Probe, InputError> {
        if sensory.len() != self.model.recent.len() {
            return Err(InputError::Dimension);
        }
        validate(sensory)?;
        let cues = salient(sensory);
        let spread = self.model.associations.spread(sensory, &cues);
        let (recalled, value) = self.recall(sensory, &cues, None);
        let forecast = self.model.predictor.read(sensory, &cues, &spread, value);
        Ok(Probe {
            forecast,
            spread,
            cues,
            recalled,
        })
    }

    /// Reuses scratch space. No learning, clock advance or rehearsal on a probe.
    pub fn predict(&mut self, sensory: &[f32]) -> Result<f32, InputError> {
        Ok(self.probe(sensory)?.forecast.value)
    }

    /// Compatibility entry for trusted, normalized numeric inputs.
    pub fn experience(&mut self, event: &str, sensory: &[f32], observation: f32) -> BrainReport {
        self.try_experience(event, sensory, observation)
            .expect("invalid Genesis event")
    }

    /// All samples and scalar targets must be finite and in [-1,1].
    /// The caller supplies a canonical event key, not a verified proposition.
    pub fn try_experience(
        &mut self,
        event: &str,
        sensory: &[f32],
        observation: f32,
    ) -> Result<BrainReport, InputError> {
        validate(&[observation])?;
        let Probe {
            forecast,
            spread,
            cues,
            recalled,
        } = self.probe(sensory)?;
        let prediction = forecast.value;
        let error = observation - prediction;
        let reflection = error - forecast.bias;
        self.model.predictor.write(sensory, observation, forecast);

        let recalled = recalled.map(|slot| self.memory.rehearse(slot).id);
        let belief_id = self
            .knowledge
            .remember(event, Origin::Observation("input".into()));
        let mut hypotheses = Vec::new();
        for (i, j) in self.model.associations.observe(sensory, &cues) {
            let key = format!("coactive({i},{j})");
            hypotheses.push(self.knowledge.remember(&key, Origin::Hypothesis));
        }
        self.knowledge.revise(16);

        let outcome = if error.abs() < 0.2 {
            Outcome::Success
        } else {
            Outcome::Failure
        };
        let slot = self.memory.total();
        let episode_id =
            self.memory
                .record(event, sensory.to_vec(), prediction, observation, outcome);
        self.memory.annotate_last(belief_id, &hypotheses);
        self.priorities
            .update(belief_id, slot, observation, prediction);
        self.index
            .observe(slot, self.memory.at(slot).unwrap(), &cues);
        for i in cues {
            self.model.recent[i] = Some(slot);
        }

        // The persistent writer trims only after the transaction, so a
        // recalled, newly evicted slot is still available for the dirty write.
        if self.memory.dirty.is_none() && self.memory.bounded {
            self.trim();
        }
        let signals = vec![
            Signal::new(RegionId::Perception, sensory.to_vec(), 1.),
            Signal::new(RegionId::Association, spread, 1.),
            Signal::new(RegionId::Evaluation, vec![forecast.uncertainty], 1.),
            Signal::new(
                RegionId::Prediction,
                vec![prediction],
                1. - forecast.uncertainty / 2.,
            ),
            Signal::new(RegionId::Reflection, vec![reflection, forecast.bias], 1.),
        ];
        Ok(BrainReport {
            episode_id,
            belief_id,
            hypotheses,
            recalled,
            prediction,
            observation,
            error,
            estimated_error: forecast.uncertainty,
            context_weight: forecast.context_weight,
            reflection,
            signals,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cycle_records_experience() {
        let mut brain = Brain::new(3);
        let report = brain.experience("light", &[0.2, 0.4, 0.8], 0.9);
        assert_eq!(report.signals.len(), 5);
        assert_eq!(brain.memory().episodes().len(), 1);
    }
    #[test]
    fn repeating_event_can_change_predictions() {
        let mut brain = Brain::new(2);
        let first = brain.experience("same", &[1.0, 0.2], 0.8).prediction;
        for _ in 0..15 {
            brain.experience("same", &[1.0, 0.2], 0.8);
        }
        let last = brain.experience("same", &[1.0, 0.2], 0.8).prediction;
        assert!((last - 0.8).abs() < (first - 0.8).abs());
    }
}
