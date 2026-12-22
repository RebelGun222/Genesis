//! Tiny region interfaces. Signals contain numeric features, not generated language.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionId {
    Perception,
    Association,
    Evaluation,
    Prediction,
    Reflection,
}

#[derive(Debug, Clone)]
pub struct Signal {
    pub source: RegionId,
    pub features: Vec<f32>,
    pub confidence: f32,
}

impl Signal {
    pub fn new(source: RegionId, features: Vec<f32>, confidence: f32) -> Self {
        Self {
            source,
            features,
            confidence: confidence.clamp(0.0, 1.0),
        }
    }
}

pub trait Region {
    fn id(&self) -> RegionId;
    fn process(&mut self, input: &[Signal]) -> Signal;
}

#[derive(Debug, Clone)]
pub struct AdaptiveRegion {
    id: RegionId,
    weights: Vec<f32>,
    bias: f32,
    learning_rate: f32,
}

impl AdaptiveRegion {
    pub fn new(id: RegionId, dimension: usize, learning_rate: f32) -> Self {
        assert!(dimension > 0);
        Self {
            id,
            weights: vec![0.1; dimension],
            bias: 0.0,
            learning_rate,
        }
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Online learning of a simple linear response; no claim of biological fidelity.
    pub fn learn(&mut self, features: &[f32], target: f32) -> f32 {
        assert_eq!(features.len(), self.weights.len());
        let prediction = self.score(features);
        let error = target - prediction;
        for (weight, x) in self.weights.iter_mut().zip(features.iter()) {
            *weight += self.learning_rate * error * x;
        }
        self.bias += self.learning_rate * error;
        error
    }

    pub fn score(&self, features: &[f32]) -> f32 {
        assert_eq!(features.len(), self.weights.len());
        self.weights
            .iter()
            .zip(features)
            .map(|(w, x)| w * x)
            .sum::<f32>()
            + self.bias
    }
}

impl Region for AdaptiveRegion {
    fn id(&self) -> RegionId {
        self.id
    }

    fn process(&mut self, input: &[Signal]) -> Signal {
        let dim = self.weights.len();
        let mut features = vec![0.0; dim];
        let mut count = 0.0;
        for signal in input {
            for (dst, src) in features.iter_mut().zip(&signal.features) {
                *dst += *src * signal.confidence;
            }
            count += signal.confidence;
        }
        if count > 0.0 {
            for x in &mut features {
                *x /= count;
            }
        }
        let activation = self.score(&features).tanh();
        Signal::new(self.id, vec![activation; dim], 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learning_changes_weights() {
        let mut region = AdaptiveRegion::new(RegionId::Prediction, 2, 0.1);
        let before = region.weights().to_vec();
        region.learn(&[1.0, 0.5], 1.0);
        assert_ne!(before, region.weights());
    }
    #[test]
    fn empty_inputs_are_finite() {
        let mut region = AdaptiveRegion::new(RegionId::Association, 2, 0.1);
        assert!(region.process(&[]).features.iter().all(|v| v.is_finite()));
    }
}
