//! Experimental belief graph. Repetition is not independent evidence.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Origin {
    Observation(String),
    Hypothesis,
    Derived(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Belief {
    pub key: String,
    pub origins: Vec<Origin>,
    pub repetitions: u64,
    pub evidence: BTreeMap<String, f32>,
    pub confidence: f32,
    pub history: Vec<f32>,
}

#[derive(Default)]
pub struct Knowledge {
    beliefs: Vec<Belief>,
    pub(crate) dirty: Option<BTreeSet<usize>>,
    index: BTreeMap<String, usize>,
    dependents: Vec<BTreeSet<usize>>,
    pending: VecDeque<usize>,
    queued: BTreeSet<usize>,
}

impl Knowledge {
    // Check cross-references first. No revisions run during restoration.
    pub(crate) fn from_records(records: Vec<Belief>) -> Option<Self> {
        let n = records.len();
        let mut graph = Self {
            beliefs: records,
            dependents: vec![BTreeSet::new(); n],
            ..Self::default()
        };
        for (id, b) in graph.beliefs.iter().enumerate() {
            if graph.index.insert(b.key.clone(), id).is_some()
                || b.repetitions == 0
                || b.origins.is_empty()
                || b.history.last() != Some(&b.confidence)
                || !b.history.iter().all(|s| (0.0..=1.).contains(s))
                || !b.evidence.values().all(|s| s.abs() <= 1.)
            {
                return None;
            }
            for origin in &b.origins {
                if let Origin::Derived(parents) = origin {
                    for &p in parents {
                        graph.dependents.get_mut(p)?.insert(id);
                    }
                }
            }
        }
        Some(graph)
    }

    pub fn beliefs(&self) -> &[Belief] {
        &self.beliefs
    }

    pub fn find(&self, key: &str) -> Option<usize> {
        self.index.get(key).copied()
    }

    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    fn enqueue(&mut self, id: usize) {
        if self.queued.insert(id) {
            self.pending.push_back(id);
        }
    }

    pub fn remember(&mut self, key: &str, mut origin: Origin) -> usize {
        if let Origin::Derived(parents) = &mut origin {
            assert!(parents.iter().all(|&p| p < self.beliefs.len()));
            parents.sort_unstable();
            parents.dedup();
        }
        let id = if let Some(&id) = self.index.get(key) {
            id
        } else {
            let id = self.beliefs.len();
            self.index.insert(key.to_owned(), id);
            self.beliefs.push(Belief {
                key: key.to_owned(),
                origins: Vec::new(),
                repetitions: 0,
                evidence: BTreeMap::new(),
                confidence: 0.5,
                history: vec![0.5],
            });
            self.dependents.push(BTreeSet::new());
            id
        };
        if let Some(dirty) = self.dirty.as_mut() {
            dirty.insert(id);
        }
        let belief = &mut self.beliefs[id];
        belief.repetitions = belief.repetitions.saturating_add(1);
        if belief.origins.contains(&origin) {
            return id;
        }
        if let Origin::Derived(ref parents) = origin {
            for &parent in parents {
                self.dependents[parent].insert(id);
            }
        }
        belief.origins.push(origin);
        self.invalidate_dependents(id);
        id
    }

    /// The caller must identify the underlying independent source, not a quotation.
    pub fn evidence(&mut self, id: usize, source: &str, strength: f32) {
        assert!(strength.is_finite() && (-1.0..=1.0).contains(&strength));
        if self.beliefs[id].evidence.get(source) == Some(&strength) {
            return;
        }
        if let Some(dirty) = self.dirty.as_mut() {
            dirty.insert(id);
        }
        self.beliefs[id]
            .evidence
            .insert(source.to_owned(), strength);
        self.invalidate_dependents(id);
    }

    /// Gather unique source evidence recursively. Cycles cannot generate evidence.
    fn sources(&self, id: usize) -> BTreeMap<String, f32> {
        let mut visited = BTreeSet::new();
        let mut stack = vec![id];
        let mut sources = BTreeMap::<String, f32>::new();
        while let Some(node) = stack.pop() {
            if !visited.insert(node) {
                continue;
            }
            let belief = &self.beliefs[node];
            for (source, &strength) in &belief.evidence {
                sources
                    .entry(source.clone())
                    .and_modify(|old| {
                        *old = old.min(strength);
                    })
                    .or_insert(strength);
            }
            for origin in &belief.origins {
                if let Origin::Derived(parents) = origin {
                    stack.extend(parents.iter().copied());
                }
            }
        }
        sources
    }

    /// Bounded event processing. This score measures inherited evidence, not proof.
    pub fn revise(&mut self, budget: usize) -> usize {
        let mut processed = 0;
        while processed < budget {
            let Some(id) = self.pending.pop_front() else {
                break;
            };
            self.queued.remove(&id);
            let sum: f32 = self.sources(id).values().sum();
            let score = 1.0 / (1.0 + (-sum).exp());
            let belief = &mut self.beliefs[id];
            if (belief.confidence - score).abs() > 0.000001 {
                if let Some(dirty) = self.dirty.as_mut() {
                    dirty.insert(id);
                }
                belief.confidence = score;
                belief.history.push(score);
            }
            // Propagate even when the score is unchanged: provenance may differ.
            // A per-call visited set would lose updates across budget boundaries;
            // instead enqueue the transitive closure only on external changes.
            processed += 1;
        }
        processed
    }

    pub fn invalidate_dependents(&mut self, root: usize) {
        let mut seen = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if seen.insert(id) {
                self.enqueue(id);
                stack.extend(self.dependents[id].iter().copied());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_is_not_confirmation() {
        let mut k = Knowledge::default();
        let a = k.remember("A", Origin::Hypothesis);
        for _ in 0..100 {
            assert_eq!(a, k.remember("A", Origin::Hypothesis));
        }
        k.revise(100);
        assert_eq!(k.beliefs()[a].confidence, 0.5);
        assert_eq!(k.beliefs()[a].repetitions, 101);
    }

    #[test]
    fn recursive_revision_handles_cycles_and_duplicate_sources() {
        let mut k = Knowledge::default();
        let a = k.remember("A", Origin::Hypothesis);
        let b = k.remember("B", Origin::Derived(vec![a]));
        k.remember("A", Origin::Derived(vec![b]));
        k.evidence(a, "experiment-1", 1.0);
        k.evidence(b, "experiment-1", 1.0);
        k.invalidate_dependents(a);
        k.revise(100);
        assert!((k.beliefs()[b].confidence - 0.7310586).abs() < 0.00001);
        k.evidence(a, "experiment-1", -1.0);
        k.invalidate_dependents(a);
        k.revise(100);
        assert!(k.beliefs()[b].confidence < 0.5);
        assert_eq!(k.pending(), 0);
    }
}
