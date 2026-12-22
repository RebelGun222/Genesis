//! Compact online fast weights. The gates are heuristics, not a trained controller.
//! See Yang et al., Gated Delta Networks, eq. 10 (https://arxiv.org/abs/2412.06464).
const PAIR_BINS: usize = 32;
const MAX_CUES: usize = 6;
const RETENTION: f32 = 0.9995;

/// Pick by magnitude, then index. Dimension-independent bound on pair expansion.
pub(crate) fn salient(input: &[f32]) -> Vec<usize> {
    let mut ids = Vec::with_capacity(MAX_CUES + 1);
    for (i, &x) in input.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        let at = ids.partition_point(|&j: &usize| input[j].abs() >= x.abs());
        if at < MAX_CUES {
            ids.insert(at, i);
            ids.truncate(MAX_CUES);
        }
    }
    ids.sort_unstable();
    ids
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Readout {
    pub value: f32,
    pub uncertainty: f32,
    pub bias: f32,
    pub context_weight: f32,
    raw: [f32; 3],
    direct_raw: f32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Predictor {
    // Separate rows predict the value, absolute residual and signed residual.
    rows: [Vec<f32>; 3],
    direct: Vec<f32>,
    #[serde(skip)]
    direct_key: Vec<f32>,
    context_weight: f32,
    trace: Vec<f32>,
    #[serde(skip)]
    key: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Predictor {
    pub fn new(dim: usize) -> Self {
        let size = 3 * dim + PAIR_BINS + 2;
        Self {
            rows: std::array::from_fn(|_| vec![0.; size]),
            direct: vec![0.; dim],
            direct_key: vec![0.; dim],
            context_weight: 0.5,
            trace: vec![0.; dim],
            key: vec![0.; size],
        }
    }

    pub(crate) fn restore_buffers(&mut self, dim: usize) -> bool {
        let size = 3 * dim + PAIR_BINS + 2;
        if self.direct.len() != dim
            || self.trace.len() != dim
            || self.rows.iter().any(|r| r.len() != size)
            || !(0.0..=1.0).contains(&self.context_weight)
            || !self.trace.iter().all(|v| v.abs() <= 1.)
            || !self
                .rows
                .iter()
                .flatten()
                .chain(&self.direct)
                .all(|v| v.is_finite())
        {
            return false;
        }
        self.key.resize(size, 0.);
        self.direct_key.resize(dim, 0.);
        true
    }

    /// Build and retain the exact key that produced this forecast. No target access.
    pub fn read(
        &mut self,
        input: &[f32],
        indices: &[usize],
        spread: &[f32],
        recalled: f32,
    ) -> Readout {
        let d = input.len();
        self.key[..d].copy_from_slice(input);
        self.key[d..2 * d].copy_from_slice(&self.trace);
        for (entry, &signal) in self.key[2 * d..3 * d].iter_mut().zip(spread) {
            *entry = 0.3 * signal;
        }
        let pairs = &mut self.key[3 * d..3 * d + PAIR_BINS];
        pairs.fill(0.);
        for (pos, &i) in indices.iter().enumerate() {
            for &j in &indices[pos + 1..] {
                let slot = (i.wrapping_mul(31) ^ j.wrapping_mul(17)) % PAIR_BINS;
                pairs[slot] += input[i] * input[j];
            }
        }
        self.key[3 * d + PAIR_BINS] = 0.25 * recalled;
        self.key[3 * d + PAIR_BINS + 1] = 0.25; // non-zero norm even for silence
        let inverse = 1.0 / dot(&self.key, &self.key).sqrt();
        for x in &mut self.key {
            *x *= inverse;
        }
        let norm = dot(input, input).sqrt().max(f32::EPSILON);
        for (k, x) in self.direct_key.iter_mut().zip(input) {
            *k = x / norm;
        }
        let raw = self.rows.each_ref().map(|row| dot(row, &self.key));
        let direct_raw = dot(&self.direct, &self.direct_key);
        let direct = direct_raw.clamp(-1., 1.);
        Readout {
            value: direct + self.context_weight * (raw[0].clamp(-1., 1.) - direct),
            context_weight: self.context_weight,
            uncertainty: raw[1].clamp(0., 2.),
            bias: raw[2].clamp(-2., 2.),
            raw,
            direct_raw,
        }
    }

    pub fn write(&mut self, input: &[f32], observation: f32, forecast: Readout) {
        let residual = observation - forecast.value;
        let direct = forecast.direct_raw.clamp(-1., 1.);
        let contextual = forecast.raw[0].clamp(-1., 1.);
        // Projected gradient of half squared loss with respect to the mixing weight.
        self.context_weight =
            (self.context_weight + 0.3 * residual * (contextual - direct)).clamp(0., 1.);
        let rate = |pred: f32| 0.18 + 0.57 * (observation - pred).abs().min(1.0);
        update(
            &mut self.direct,
            &self.direct_key,
            forecast.direct_raw,
            observation,
            RETENTION,
            rate(direct),
        );
        let gain = rate(contextual);
        for (((row, raw), target), rate) in self
            .rows
            .iter_mut()
            .zip(forecast.raw)
            .zip([observation, residual.abs(), residual])
            .zip([gain, 0.14, 0.14])
        {
            update(row, &self.key, raw, target, RETENTION, rate);
        }
        // Only committed observations advance causal time. A read never advances it.
        for (state, &x) in self.trace.iter_mut().zip(input) {
            *state = 0.1 * *state + 0.9 * x;
        }
    }
}

fn update(weights: &mut [f32], key: &[f32], raw: f32, target: f32, retention: f32, gain: f32) {
    // Use the unbounded inner product of the decayed weights, not the clipped display value.
    let correction = gain * (target - retention * raw);
    for (weight, x) in weights.iter_mut().zip(key) {
        *weight = retention * *weight + correction * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overwriting_one_key_preserves_orthogonal_content_up_to_decay() {
        let mut row = [0.2, 0.8];
        update(&mut row, &[1., 0.], 0.2, -0.5, 0.9, 1.);
        assert!((row[0] + 0.5).abs() < 1e-6);
        assert!((row[1] - 0.72).abs() < 1e-6);
    }
    #[test]
    fn strongest_cues_are_stable_and_bounded() {
        assert_eq!(
            salient(&[0., -0.1, 0.3, -1., 0.4, 0.8, 0.6, 0.55]),
            [2, 3, 4, 5, 6, 7]
        );
        assert_eq!(salient(&[1.; 20]), [0, 1, 2, 3, 4, 5]);
    }
}
