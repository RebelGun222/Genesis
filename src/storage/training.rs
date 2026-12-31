//! Append-only supervised training. One durable acknowledgement per row.
//! A separate, frozen evaluation pass never writes the model or the archive.
use super::{read_episode, Error as StorageError, Store};
use crate::{Brain, InputError};
use std::io::Read;
use std::path::Path;

pub const MAX_ROWS: usize = 4096;
pub const MAX_BATCH: usize = 256;
pub const MAX_DIM: usize = 256;
const MAX_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error(transparent)]
    Input(#[from] InputError),
    #[error("dataset: {0}")]
    Io(#[from] std::io::Error),
    #[error("expected 1..4096 records in at most 4 MiB")]
    Size,
    #[error("line {0}: expected topic, target and 1..256 features of consistent width, values in [-1,1]")]
    Format(usize),
    #[error("archive differs at record {0}, use its original dataset or a new database")]
    Mismatch(usize),
    #[error("batch must be 1..256")]
    Limit,
}

struct Row {
    topic: String,
    target: f32,
    x: Vec<f32>,
}

fn read(path: &Path) -> Result<Vec<Row>, Error> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(Error::Size);
    }
    let text = std::str::from_utf8(&bytes).map_err(|e| {
        Error::Format(
            1 + bytes[..e.valid_up_to()]
                .iter()
                .filter(|&&b| b == b'\n')
                .count(),
        )
    })?;
    let mut rows: Vec<Row> = Vec::new();
    for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if rows.len() == MAX_ROWS {
            return Err(Error::Size);
        }
        let mut fields = line.split_whitespace();
        let topic = fields.next().unwrap();
        if topic.len() > 128 || topic.chars().any(char::is_control) {
            return Err(Error::Format(i + 1));
        }
        let mut numbers = fields.map(|s| {
            s.parse::<f32>()
                .ok()
                .filter(|v| (-1.0..=1.0).contains(v))
                .ok_or(Error::Format(i + 1))
        });
        let target = numbers.next().ok_or(Error::Format(i + 1))??;
        let x = numbers.take(MAX_DIM + 1).collect::<Result<Vec<_>, _>>()?;
        if x.is_empty() || x.len() > MAX_DIM || rows.first().is_some_and(|r| r.x.len() != x.len()) {
            return Err(Error::Format(i + 1));
        }
        rows.push(Row {
            topic: topic.into(),
            target,
            x,
        });
    }
    if rows.is_empty() {
        return Err(Error::Size);
    }
    Ok(rows)
}

#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub struct Metrics {
    pub count: usize,
    absolute: f64,
    squared: f64,
}
impl Metrics {
    fn add(&mut self, expected: f32, actual: f32) {
        let e = f64::from(expected) - f64::from(actual);
        self.absolute += e.abs();
        self.squared += e * e;
        self.count += 1;
    }
    pub fn mae(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.absolute / self.count as f64)
        }
    }
    pub fn rmse(&self) -> Option<f64> {
        (self.count > 0).then(|| (self.squared / self.count as f64).sqrt())
    }
}

#[derive(Debug)]
pub struct Training {
    pub skipped: usize,
    pub total: usize,
    pub online: Metrics,
}

pub fn train(state: &Path, file: &Path, limit: usize) -> Result<Training, Error> {
    if !(1..=MAX_BATCH).contains(&limit) {
        return Err(Error::Limit);
    }
    // Validate the entire input before opening a writable database.
    let rows = read(file)?;
    let (mut store, mut brain) = Store::open(state, rows[0].x.len())?;
    let skipped = brain.memory().total();
    if skipped > rows.len() {
        return Err(Error::Mismatch(rows.len() + 1));
    }
    let tx = store.db.transaction().map_err(StorageError::from)?;
    for (slot, row) in rows.iter().take(skipped).enumerate() {
        let episode = read_episode(&tx, slot, &brain)?;
        if episode.event != row.topic
            || episode.features != row.x
            || episode.observation != row.target
        {
            return Err(Error::Mismatch(slot + 1));
        }
    }
    tx.commit().map_err(StorageError::from)?;
    let mut online = Metrics::default();
    for row in rows.iter().skip(skipped).take(limit) {
        let result = brain.try_experience(&row.topic, &row.x, row.target)?;
        store.commit(&mut brain)?;
        online.add(result.prediction, row.target);
    }
    Ok(Training {
        skipped,
        total: rows.len(),
        online,
    })
}

pub fn evaluate(state: &Path, file: &Path) -> Result<(Metrics, Metrics), Error> {
    let rows = read(file)?;
    let mut brain: Brain = super::load_active(state)?;
    let mut metrics = Metrics::default();
    let mut zero = Metrics::default();
    for row in rows {
        metrics.add(brain.predict(&row.x)?, row.target);
        zero.add(0., row.target);
    }
    Ok((metrics, zero))
}
