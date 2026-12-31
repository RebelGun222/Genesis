//! Independent next-token learner. No symbolic parser or task-specific features.
mod checkpoint;
mod network;
pub use checkpoint::{fit, load};
use network::Net;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::Path,
};

const CONTEXT: usize = 32;
const VOCAB: usize = 256;
const ROWS: usize = 16384;
const BYTES: u64 = 4 * 1024 * 1024;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("expected 1..=32 context words and one target, each up to 96 UTF-8 bytes")]
    Example,
    #[error("expected 1..=16384 examples, 2..=256 words, at most 4 MiB per file")]
    Corpus,
    #[error("expected 1..=4096 updates per run")]
    Budget,
    #[error("unknown word: {0}")]
    Unknown(String),
    #[error("invalid or incompatible neural checkpoint")]
    Checkpoint,
    #[error("omit the seed when resuming an existing model")]
    Resume,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Sql(#[from] rusqlite::Error),
}
type Result<T> = std::result::Result<T, Error>;

#[derive(Default)]
pub struct Corpus {
    pairs: Vec<(Vec<String>, String)>,
    words: BTreeSet<String>,
}
fn valid_word(s: &str) -> bool {
    !s.is_empty() && s.len() <= 96 && !s.chars().any(|c| c.is_whitespace() || c.is_control())
}
impl Corpus {
    pub fn push(&mut self, input: &[&str], target: &str) -> Result<()> {
        if !(1..=CONTEXT).contains(&input.len())
            || !valid_word(target)
            || !input.iter().all(|w| valid_word(w))
        {
            return Err(Error::Example);
        }
        if self.pairs.len() >= ROWS {
            return Err(Error::Corpus);
        }
        let new: BTreeSet<_> = input
            .iter()
            .copied()
            .chain([target])
            .filter(|w| !self.words.contains(*w))
            .collect();
        if self.words.len() + new.len() > VOCAB {
            return Err(Error::Corpus);
        }
        self.words.extend(new.into_iter().map(str::to_owned));
        self.pairs
            .push((input.iter().map(|w| w.to_string()).collect(), target.into()));
        Ok(())
    }
    pub fn read(path: impl AsRef<Path>, plain: bool) -> Result<Self> {
        let mut s = String::new();
        File::open(path)?.take(BYTES + 1).read_to_string(&mut s)?;
        if s.len() as u64 > BYTES {
            return Err(Error::Corpus);
        }
        let mut data = Self::default();
        for line in s
            .trim_start_matches('\u{feff}')
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            if plain {
                let words: Vec<_> = line.split_whitespace().take(ROWS + 2).collect();
                for i in 1..words.len() {
                    data.push(&words[i.saturating_sub(CONTEXT)..i], words[i])?;
                }
            } else {
                let (x, y) = line.split_once('\t').ok_or(Error::Example)?;
                data.push(
                    &x.split_whitespace().take(CONTEXT + 1).collect::<Vec<_>>(),
                    y,
                )?;
            }
        }
        if data.pairs.is_empty() {
            return Err(Error::Corpus);
        }
        Ok(data)
    }
}

// SplitMix64. Initialisation and sample selection have separate resumable streams.
#[derive(Clone, Serialize, Deserialize)]
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn symmetric(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8388608. - 1.
    }
    fn index(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Model {
    words: BTreeMap<String, usize>,
    net: Net,
    init: Random,
    sampler: Random,
}
#[derive(Debug)]
pub struct Scores {
    pub count: usize,
    pub hits: usize,
    pub mean_loss: f64,
}
impl Model {
    pub fn new(data: &Corpus, seed: u64) -> Result<Self> {
        let mut init = Random(seed);
        let mut model = Self {
            words: BTreeMap::new(),
            net: Net::new(&mut init),
            init,
            sampler: Random(seed ^ 0xb21aa0741c36bac9),
        };
        model.extend(data)?;
        Ok(model)
    }
    pub fn steps(&self) -> u64 {
        self.net.steps
    }
    pub fn vocab(&self) -> usize {
        self.words.len()
    }
    pub fn parameters(&self) -> usize {
        self.net.size()
    }
    fn extend(&mut self, data: &Corpus) -> Result<()> {
        if data.pairs.is_empty() {
            return Err(Error::Corpus);
        }
        for w in &data.words {
            let id = self.words.len();
            self.words.entry(w.clone()).or_insert(id);
        }
        if !(2..=VOCAB).contains(&self.vocab()) {
            return Err(Error::Corpus);
        }
        self.net.expand(self.vocab(), &mut self.init);
        Ok(())
    }
    fn valid(&self) -> bool {
        (2..=VOCAB).contains(&self.vocab())
            && self.net.valid(self.vocab())
            && self.words.keys().all(|w| valid_word(w))
            && self
                .words
                .values()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(0..self.vocab())
    }
    fn id(&self, s: &str) -> Result<usize> {
        self.words
            .get(s)
            .copied()
            .ok_or_else(|| Error::Unknown(s.into()))
    }
    fn encode(&self, input: &[String]) -> Result<Vec<usize>> {
        if !(1..=CONTEXT).contains(&input.len()) {
            return Err(Error::Example);
        }
        input.iter().map(|w| self.id(w)).collect()
    }
    pub fn train(&mut self, data: &Corpus, updates: usize) -> Result<()> {
        if !(1..=4096).contains(&updates) || self.steps().checked_add(updates as u64).is_none() {
            return Err(Error::Budget);
        }
        let mut next = self.clone();
        next.extend(data)?;
        let rows = data
            .pairs
            .iter()
            .map(|(x, y)| Ok((next.encode(x)?, next.id(y)?)))
            .collect::<Result<Vec<_>>>()?;
        next.net.train(&rows, &mut next.sampler, updates);
        if !next.valid() {
            return Err(Error::Checkpoint);
        }
        *self = next;
        Ok(())
    }
    pub fn evaluate(&self, data: &Corpus, uniform: bool) -> Result<(Scores, Vec<bool>)> {
        if data.pairs.is_empty() {
            return Err(Error::Corpus);
        }
        let mut hits = Vec::new();
        let mut loss = 0.;
        for (x, y) in &data.pairs {
            let id = self.id(y)?;
            let (best, _, nll) = self.net.score(&self.encode(x)?, id, uniform);
            if !nll.is_finite() {
                return Err(Error::Checkpoint);
            }
            hits.push(best == id);
            loss += f64::from(nll);
        }
        Ok((
            Scores {
                count: hits.len(),
                hits: hits.iter().filter(|&&b| b).count(),
                mean_loss: loss / hits.len() as f64,
            },
            hits,
        ))
    }
    pub fn predict(&self, x: &[String]) -> Result<(&str, f32)> {
        let (i, p, _) = self.net.score(&self.encode(x)?, 0, false);
        if !p.is_finite() {
            return Err(Error::Checkpoint);
        }
        let word = self
            .words
            .iter()
            .find(|(_, id)| **id == i)
            .ok_or(Error::Checkpoint)?
            .0;
        Ok((word, p))
    }
}
