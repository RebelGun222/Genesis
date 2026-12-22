//! Event-driven associative memory. Logical time is independent of wall time.
use std::collections::VecDeque;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Network {
    activity: Vec<f32>,
    edges: Vec<Vec<(usize, f32)>>,
    queue: VecDeque<(usize, f32)>,
}

impl Network {
    pub fn new(size: usize) -> Self {
        Self {
            activity: vec![0.0; size],
            edges: vec![Vec::new(); size],
            queue: VecDeque::new(),
        }
    }

    pub(crate) fn valid(&self, dimension: usize) -> bool {
        self.activity.len() == dimension
            && self.edges.len() == dimension
            && self.activity.iter().all(|a| a.abs() <= 1.)
            && self.edges.iter().all(|edges| {
                edges.len() <= 12 && edges.iter().all(|(to, w)| *to < dimension && w.abs() <= 1.)
            })
            && self.queue.len() <= 4096
            && self
                .queue
                .iter()
                .all(|(to, v)| *to < dimension && v.abs() <= 1.)
    }

    pub fn connect(&mut self, from: usize, to: usize, weight: f32) {
        assert!(from < self.activity.len() && to < self.activity.len());
        assert!(weight.is_finite());
        let clipped = weight.clamp(-1., 1.);
        if let Some(edge) = self.edges[from].iter_mut().find(|e| e.0 == to) {
            edge.1 = clipped;
        } else {
            self.edges[from].push((to, clipped));
        }
    }

    pub fn stimulate(&mut self, node: usize, value: f32) {
        assert!(node < self.activity.len() && value.is_finite());
        if self.queue.len() < 4096 {
            self.queue.push_back((node, value.clamp(-1.0, 1.0)));
        }
    }

    /// One transient probe. The queue is local so a speculative read cannot
    /// consume or append to any pending events, or train its own associations.
    pub(crate) fn spread(&self, input: &[f32], cues: &[usize]) -> Vec<f32> {
        let mut output = vec![0.0; input.len()];
        let mut queue = VecDeque::new();
        for &node in cues {
            queue.push_back((node, input[node]));
        }
        // Every hop transmits at most half the absolute incoming mass.
        // Six starting nodes, 0.01 cutoff and a hard limit on total work.
        for _ in 0..128 {
            let Some((source, value)) = queue.pop_front() else {
                break;
            };
            let outgoing = &self.edges[source];
            let mass: f32 = outgoing.iter().map(|(_, w)| w.abs()).sum();
            let scale = 0.5 * value / mass.max(1.0);
            for &(target, weight) in outgoing {
                let signal = scale * weight;
                if signal.abs() >= 0.01 {
                    output[target] = (output[target] + signal).clamp(-1., 1.);
                    queue.push_back((target, signal));
                }
            }
        }
        output
    }

    /// The online path uses only co-observed features as support. Internally
    /// activated neighbors are deliberately excluded from consolidation.
    pub(crate) fn observe(&mut self, input: &[f32], cues: &[usize]) -> Vec<(usize, usize)> {
        const FAN_OUT: usize = 12;
        let active: Vec<_> = cues.iter().copied().filter(|&i| input[i] > 0.5).collect();
        let mut pairs = Vec::new();
        for (pos, &a) in active.iter().enumerate() {
            for (to, weight) in &mut self.edges[a] {
                if !active.contains(to) {
                    *weight *= 0.97;
                }
            }
            for &b in &active[pos + 1..] {
                pairs.push((a, b));
                let rate = 0.2 * input[a] * input[b];
                for (from, to) in [(a, b), (b, a)] {
                    let edges = &mut self.edges[from];
                    if let Some((_, w)) = edges.iter_mut().find(|e| e.0 == to) {
                        *w += rate * (1.0 - *w);
                    } else if edges.len() < FAN_OUT {
                        edges.push((to, rate));
                    } else {
                        // Replace only weak access paths. Episodes retain the pair.
                        let weakest = edges
                            .iter_mut()
                            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                            .unwrap();
                        if weakest.1.abs() < rate {
                            *weakest = (to, rate);
                        }
                    }
                }
            }
        }
        pairs
    }

    /// Learn candidate links from co-activation, without asserting factual truth.
    /// The cap bounds new outgoing connections per node.
    pub fn discover(&mut self, threshold: f32, cap: usize) -> usize {
        assert!(threshold.is_finite() && (0.0..=1.0).contains(&threshold));
        let active: Vec<usize> = self
            .activity
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (*a > threshold).then_some(i))
            .collect();
        let mut added = 0;
        for &source in &active {
            for &target in &active {
                if self.edges[source].len() >= cap {
                    break;
                }
                if source != target && !self.edges[source].iter().any(|e| e.0 == target) {
                    self.edges[source].push((target, 0.1));
                    added += 1;
                }
            }
        }
        added
    }

    /// Weaken access paths without deleting the stored graph.
    pub fn decay_links(&mut self, factor: f32) {
        assert!(factor.is_finite() && (0.0..=1.0).contains(&factor));
        for edges in &mut self.edges {
            for (_, weight) in edges {
                *weight *= factor;
            }
        }
    }

    pub fn link_weight(&self, source: usize, target: usize) -> Option<f32> {
        self.edges
            .get(source)?
            .iter()
            .find(|e| e.0 == target)
            .map(|e| e.1)
    }

    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    pub fn activity(&self) -> &[f32] {
        &self.activity
    }

    /// Process one event, with inhibition, leakage and bounded propagation.
    pub fn step(&mut self) -> bool {
        let Some((node, value)) = self.queue.pop_front() else {
            return false;
        };
        for a in &mut self.activity {
            *a *= 0.99;
        }
        let before = self.activity[node];
        self.activity[node] = (before + value).clamp(-1.0, 1.0);
        let change = self.activity[node] - before;
        for &(target, weight) in &self.edges[node] {
            let signal = change * weight * 0.5;
            if signal.abs() >= 0.01 && self.queue.len() < 4096 {
                self.queue.push_back((target, signal));
            }
        }
        true
    }

    pub fn run(&mut self, budget: usize) -> usize {
        (0..budget).take_while(|_| self.step()).count()
    }

    /// Local co-activation learning for existing connections.
    pub fn consolidate(&mut self, rate: f32) {
        assert!(rate.is_finite() && (0.0..=1.0).contains(&rate));
        for (source, edges) in self.edges.iter_mut().enumerate() {
            for (target, weight) in edges {
                *weight = (*weight + rate * self.activity[source] * self.activity[*target])
                    .clamp(-1.0, 1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coactivation_creates_retrievable_association() {
        let mut net = Network::new(3);
        net.stimulate(0, 1.0);
        net.stimulate(1, 1.0);
        net.run(100);
        assert_eq!(net.discover(0.5, 2), 2);
        assert_eq!(net.discover(0.5, 2), 0);
        assert_eq!(net.link_weight(0, 2), None);
        let before = net.link_weight(0, 1).unwrap();
        net.consolidate(0.2);
        assert!(net.link_weight(0, 1).unwrap() > before);
        net.decay_links(0.5);
        assert!(net.link_weight(0, 1).is_some());
    }

    #[test]
    fn discovery_respects_capacity() {
        let mut net = Network::new(4);
        for i in 0..4 {
            net.stimulate(i, 1.0);
        }
        net.run(100);
        assert_eq!(net.discover(0.5, 1), 4);
        assert!(net.edges.iter().all(|e| e.len() <= 1));
    }

    #[test]
    fn one_stimulus_reaches_indirect_memory() {
        let mut net = Network::new(3);
        net.connect(0, 1, 0.9);
        net.connect(1, 2, 0.9);
        net.stimulate(0, 1.0);
        net.run(100);
        assert!(net.activity()[2] > 0.1);
        assert_eq!(net.pending(), 0);
    }

    #[test]
    fn recurrent_activity_is_bounded() {
        let mut net = Network::new(2);
        net.connect(0, 1, 1.0);
        net.connect(1, 0, 1.0);
        net.stimulate(0, 1.0);
        net.run(100);
        assert_eq!(net.pending(), 0);
        assert!(net.activity().iter().all(|a| a.abs() <= 1.0));
    }

    #[test]
    fn inhibition_reduces_activation() {
        let mut net = Network::new(2);
        net.connect(0, 1, -1.0);
        net.stimulate(1, 0.8);
        net.stimulate(0, 1.0);
        net.run(100);
        assert!(net.activity()[1] < 0.5);
    }

    #[test]
    fn consolidation_strengthens_existing_association() {
        let mut net = Network::new(2);
        net.connect(0, 1, 0.5);
        net.stimulate(0, 1.0);
        net.run(100);
        net.consolidate(0.1);
        assert!(net.edges[0][0].1 > 0.5);
    }
}
