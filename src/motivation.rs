//! Bounded intrinsic task selection. Prediction error alone is not a reward.
use std::collections::BTreeMap;

#[derive(Debug, Default, Clone)]
struct History {
    fast: f64,
    slow: f64,
    visits: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub id: u64,
    pub uncertainty: f64,
    pub contradiction: f64,
    pub unfinished: f64,
    pub cost: f64,
}

#[derive(Debug, Default)]
pub struct Motivation {
    history: BTreeMap<u64, History>,
}

impl Motivation {
    /// Record a measured prediction loss, not a self-reported reward.
    pub fn observe(&mut self, id: u64, loss: f64) {
        if !loss.is_finite() || !(0.0..=1.0).contains(&loss) {
            return;
        }
        let h = self.history.entry(id).or_default();
        if h.visits == 0 {
            h.fast = loss;
            h.slow = loss;
        } else {
            h.fast += 0.3 * (loss - h.fast);
            h.slow += 0.05 * (loss - h.slow);
        }
        h.visits = h.visits.saturating_add(1);
    }

    pub fn progress(&self, id: u64) -> f64 {
        self.history
            .get(&id)
            .map_or(0.0, |h| (h.slow - h.fast).max(0.0))
    }

    pub fn select(&self, candidates: &[Candidate], budget: f64) -> Option<u64> {
        if !budget.is_finite() || budget <= 0.0 {
            return None;
        }
        candidates
            .iter()
            .filter(|c| {
                c.cost.is_finite()
                    && c.cost > 0.0
                    && c.cost <= budget
                    && [c.uncertainty, c.contradiction, c.unfinished]
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            })
            .map(|c| {
                let visits = self.history.get(&c.id).map_or(0, |h| h.visits);
                let exploration = 0.2 / (1.0 + visits as f64).sqrt();
                let score = (2.0 * self.progress(c.id)
                    + exploration * c.uncertainty
                    + 0.3 * c.contradiction
                    + 0.2 * c.unfinished)
                    / c.cost.sqrt();
                (c.id, score)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(id, _)| id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: u64, cost: f64) -> Candidate {
        Candidate {
            id,
            uncertainty: 1.0,
            contradiction: 0.0,
            unfinished: 0.0,
            cost,
        }
    }

    #[test]
    fn improvement_beats_constant_error() {
        let mut m = Motivation::default();
        for i in 0..20 {
            m.observe(1, 0.8);
            m.observe(2, 0.8 - f64::from(i) * 0.04);
        }
        assert_eq!(m.progress(1), 0.0);
        assert!(m.progress(2) > 0.0);
        assert_eq!(m.select(&[candidate(1, 1.0), candidate(2, 1.0)], 1.0), Some(2));
    }

    #[test]
    fn respects_budget_and_invalid_inputs() {
        let m = Motivation::default();
        assert_eq!(m.select(&[candidate(1, 2.0), candidate(2, 1.0)], 1.0), Some(2));
        assert_eq!(m.select(&[candidate(1, f64::NAN)], 1.0), None);
    }
}
