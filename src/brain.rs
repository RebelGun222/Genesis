use crate::memory::{Memory, Outcome};
use crate::regions::{AdaptiveRegion, Region, RegionId, Signal};

#[derive(Debug, Clone)]
pub struct BrainReport {
    pub episode_id: u64,
    pub prediction: f32,
    pub observation: f32,
    pub error: f32,
    pub reflection: f32,
    pub signals: Vec<Signal>,
}

pub struct Brain {
    regions: Vec<AdaptiveRegion>,
    memory: Memory,
    dimension: usize,
}

impl Brain {
    pub fn new(dimension: usize) -> Self {
        assert!(dimension > 0);
        let ids = [
            RegionId::Perception,
            RegionId::Association,
            RegionId::Evaluation,
            RegionId::Prediction,
            RegionId::Reflection,
        ];
        Self {
            regions: ids.iter().copied().map(|id| AdaptiveRegion::new(id, dimension, 0.05)).collect(),
            memory: Memory::new(),
            dimension,
        }
    }

    pub fn memory(&self) -> &Memory { &self.memory }

    /// One observable cycle: sensory features -> communicating regions ->
    /// prediction -> observation -> error signal -> adaptation -> episode.
    pub fn experience(&mut self, event: &str, sensory: &[f32], observation: f32) -> BrainReport {
        assert_eq!(sensory.len(), self.dimension);
        let mut signals = vec![Signal::new(RegionId::Perception, sensory.to_vec(), 1.0)];
        for region in &mut self.regions {
            if region.id() != RegionId::Perception {
                let signal = region.process(&signals);
                signals.push(signal);
            }
        }
        let prediction = signals.iter()
            .find(|signal| signal.source == RegionId::Prediction)
            .map(|signal| signal.features[0])
            .unwrap_or(0.0);

        let error = observation - prediction;
        for region in &mut self.regions {
            let target = match region.id() {
                RegionId::Prediction => observation,
                RegionId::Evaluation => error.abs(),
                RegionId::Reflection => error,
                _ => continue,
            };
            region.learn(sensory, target);
        }
        let reflection = signals.iter().find(|s| s.source == RegionId::Reflection)
            .map(|s| s.features[0]).unwrap_or(0.0);
        let outcome = if error.abs() < 0.2 { Outcome::Success } else { Outcome::Failure };
        let episode_id = self.memory.record(event, sensory.to_vec(), prediction, observation, outcome);
        BrainReport { episode_id, prediction, observation, error, reflection, signals }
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
        for _ in 0..15 { brain.experience("same", &[1.0, 0.2], 0.8); }
        let last = brain.experience("same", &[1.0, 0.2], 0.8).prediction;
        assert!((last - 0.8).abs() < (first - 0.8).abs());
    }
}
