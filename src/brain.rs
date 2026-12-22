use crate::association::Network;
use crate::delta::{salient, Predictor, Readout};
use crate::knowledge::{Knowledge, Origin};
use crate::memory::{Memory, Outcome};
use crate::regions::{RegionId, Signal};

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
    pub(crate) model: Model,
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

    pub(crate) fn valid_recall_index(&self) -> bool {
        let mut recent = vec![None; self.dimension()];
        for (slot, episode) in self.memory.episodes().iter().enumerate() {
            for i in salient(&episode.features) {
                recent[i] = Some(slot);
            }
        }
        self.model.recent == recent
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

    fn recall(&self, input: &[f32], cues: &[usize]) -> (Option<usize>, f32) {
        let energy: f32 = input.iter().map(|x| x * x).sum();
        let mut best = 0.0;
        let mut recalled = (None, 0.0);
        for &i in cues {
            let Some(slot) = self.model.recent[i] else {
                continue;
            };
            let episode = &self.memory.episodes()[slot];
            let mut product = 0.0;
            let mut stored_energy = 0.0;
            for (x, y) in input.iter().zip(&episode.features) {
                product += x * y;
                stored_energy += y * y;
            }
            let scale = (energy * stored_energy).sqrt();
            if scale <= f32::EPSILON {
                continue;
            }
            let similarity = (product / scale).clamp(-1., 1.);
            // The archive remains intact. Independent corrections can attenuate
            // the influence of a previously recalled event on future predictions.
            let trust = episode
                .belief_id
                .map_or(1.0, |id| 2.0 * self.knowledge.beliefs()[id].confidence);
            let relevance = similarity * self.memory.accessibility(episode) * trust;
            if similarity >= 0.6 && relevance > best {
                best = relevance;
                recalled = (Some(slot), episode.observation * relevance);
            }
        }
        recalled
    }

    fn probe(&mut self, sensory: &[f32]) -> Result<Probe, InputError> {
        if sensory.len() != self.model.recent.len() {
            return Err(InputError::Dimension);
        }
        validate(sensory)?;
        let cues = salient(sensory);
        let spread = self.model.associations.spread(sensory, &cues);
        let (recalled, value) = self.recall(sensory, &cues);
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
        let slot = self.memory.episodes().len();
        let episode_id =
            self.memory
                .record(event, sensory.to_vec(), prediction, observation, outcome);
        self.memory.annotate_last(belief_id, &hypotheses);
        for i in cues {
            self.model.recent[i] = Some(slot);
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
