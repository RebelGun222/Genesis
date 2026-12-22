//! SQLite format v1. Acknowledged mutations have one common transaction boundary.
//! The header covers all model state except scratch buffers and indexed records.
use crate::{brain::Model, Belief, Brain, Episode, Knowledge, Memory};
use rusqlite::{params, Connection, OpenFlags, Transaction, TransactionBehavior};
use serde::{de::DeserializeOwned, Serialize};
use std::path::Path;

const APP: i32 = 0x47454e53; // GENS
const VERSION: i32 = 1;
const EPISODE: i64 = 1;
const BELIEF: i64 = 2;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("SQLite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a Genesis database or missing schema")]
    Foreign,
    #[error("unsupported Genesis format {0}")]
    Version(i32),
    #[error("invalid Genesis checkpoint: {0}")]
    Invalid(&'static str),
    #[error("expected {expected} inputs, got {actual}")]
    Dimension { expected: usize, actual: usize },
    #[error("another writer committed first, reopen the database")]
    Conflict,
    #[error("storage worker stopped: {0}")]
    Worker(#[from] tokio::task::JoinError),
}

type Result<T> = std::result::Result<T, Error>;

pub(crate) struct Store {
    db: Connection,
    revision: i64,
}

fn encode(value: &impl Serialize) -> Result<Vec<u8>> {
    postcard::to_allocvec(value).map_err(|_| Error::Invalid("encoding"))
}

fn decode<T: DeserializeOwned>(data: &[u8]) -> Result<T> {
    let (value, rest) = postcard::take_from_bytes(data).map_err(|_| Error::Invalid("encoding"))?;
    if !rest.is_empty() {
        return Err(Error::Invalid("trailing bytes"));
    }
    Ok(value)
}

fn checksum(kind: i64, slot: i64, data: &[u8]) -> u32 {
    let mut crc = crc32fast::Hasher::new();
    crc.update(&kind.to_le_bytes());
    crc.update(&slot.to_le_bytes());
    crc.update(data);
    crc.finalize()
}

fn read_records<T: DeserializeOwned>(
    tx: &Transaction<'_>,
    kind: i64,
    count: usize,
) -> Result<Vec<T>> {
    let mut query = tx.prepare("SELECT slot,data,crc FROM records WHERE kind=?1 ORDER BY slot")?;
    let mut rows = query.query([kind])?;
    let mut records = Vec::new();
    while let Some(row) = rows.next()? {
        let slot: i64 = row.get(0)?;
        let data = row.get::<_, Vec<u8>>(1)?;
        if slot != records.len() as i64 || checksum(kind, slot, &data) != row.get::<_, u32>(2)? {
            return Err(Error::Invalid("record sequence or checksum"));
        }
        records.push(decode(&data)?);
    }
    if records.len() != count {
        return Err(Error::Invalid("record count"));
    }
    Ok(records)
}

fn write_changes<T: Serialize>(
    tx: &Transaction<'_>,
    kind: i64,
    values: &[T],
    changed: &std::collections::BTreeSet<usize>,
) -> Result<()> {
    let mut insert = tx.prepare_cached(
        "INSERT INTO records(kind,slot,data,crc) VALUES(?1,?2,?3,?4)
         ON CONFLICT(kind,slot) DO UPDATE SET data=excluded.data, crc=excluded.crc",
    )?;
    for &slot in changed {
        let data = encode(&values[slot])?;
        insert.execute(params![
            kind,
            slot as i64,
            &data,
            checksum(kind, slot as i64, &data)
        ])?;
    }
    Ok(())
}

fn core(brain: &Brain) -> Result<Vec<u8>> {
    encode(&(
        brain.memory().episodes().len(),
        brain.knowledge().beliefs().len(),
        &brain.model,
        brain.memory().tick(),
    ))
}

fn check_format(tx: &Transaction<'_>) -> Result<()> {
    let app: i32 = tx.query_row("PRAGMA application_id", [], |row| row.get(0))?;
    if app != APP {
        return Err(Error::Foreign);
    }
    let version: i32 = tx.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version != VERSION {
        return Err(Error::Version(version));
    }
    Ok(())
}

fn restore(tx: &Transaction<'_>) -> Result<(i64, Brain)> {
    check_format(tx)?;
    let (revision, data, crc): (i64, Vec<u8>, u32) = tx.query_row(
        "SELECT revision,data,crc FROM checkpoint WHERE id=1",
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    if revision < 0 || checksum(0, revision, &data) != crc {
        return Err(Error::Invalid("header checksum"));
    }
    let (n, m, model, tick): (usize, usize, Model, u64) = decode(&data)?;
    let mut brain = Brain {
        model,
        memory: Memory::new(),
        knowledge: Knowledge::default(),
    };
    brain.memory.advance(tick);
    if !brain.restore_core() {
        return Err(Error::Invalid("model dimensions or weights"));
    }
    let beliefs = read_records::<Belief>(tx, BELIEF, m)?;
    brain.knowledge = Knowledge::from_records(beliefs).ok_or(Error::Invalid("belief graph"))?;
    let episodes = read_records::<Episode>(tx, EPISODE, n)?;
    let mut last_id = 0;
    for e in &episodes {
        if e.id <= last_id
            || e.id > e.last_access_tick
            || e.last_access_tick > brain.memory.tick()
            || e.repetitions == 0
            || e.features.len() != brain.dimension()
            || !e.features.iter().all(|v| v.abs() <= 1.)
            || ![e.expectation, e.observation].iter().all(|v| v.abs() <= 1.)
            || !(0.0..=1.0).contains(&e.importance)
            || e.belief_id.is_none()
            || e.belief_id != brain.knowledge.find(&e.event)
            || e.hypotheses.iter().any(|&id| id >= m)
        {
            return Err(Error::Invalid("episode metadata"));
        }
        last_id = e.id;
    }
    brain.memory.episodes = episodes;
    if !brain.valid_recall_index() || brain.memory.tick() > u64::MAX - 2 {
        return Err(Error::Invalid("recall index or clock"));
    }
    Ok((revision, brain))
}

/// Read the complete committed state without creating a file or rehearsing any episode.
pub fn load(path: impl AsRef<Path>) -> Result<Brain> {
    let path = path.as_ref();
    match read_snapshot(path, OpenFlags::SQLITE_OPEN_READ_ONLY) {
        // A crash can leave dirty pages on disk. Allow only SQLite's recovery
        // to write them back. Never turn a missing file into a fresh database.
        Err(Error::Sqlite(rusqlite::Error::SqliteFailure(code, _)))
            if code.extended_code.get() == rusqlite::ffi::SQLITE_READONLY_ROLLBACK =>
        {
            read_snapshot(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        }
        result => result,
    }
}

fn read_snapshot(path: &Path, flags: OpenFlags) -> Result<Brain> {
    let mut db = Connection::open_with_flags(path, flags)?;
    db.pragma_update(None, "query_only", true)?;
    let tx = db.transaction()?;
    let (_, brain) = restore(&tx)?;
    tx.commit()?;
    Ok(brain)
}

impl Store {
    pub(crate) fn open(path: &Path, dimension: usize) -> Result<(Self, Brain)> {
        if dimension == 0 {
            return Err(Error::Invalid("zero dimension"));
        }
        // SQLite treats these as temporary databases, which cannot survive exit.
        if path.as_os_str().is_empty() || path == Path::new(":memory:") {
            return Err(Error::Invalid("expected a persistent file path"));
        }
        let existed = path.try_exists()?;
        let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE;
        if !existed {
            flags |= OpenFlags::SQLITE_OPEN_CREATE;
        }
        let mut db = Connection::open_with_flags(path, flags)?;
        db.pragma_update(None, "synchronous", "EXTRA")?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let app: i32 = tx.query_row("PRAGMA application_id", [], |row| row.get(0))?;
        let (revision, mut brain) = if !existed && app == 0 {
            let objects: i64 =
                tx.query_row("SELECT count(*) FROM sqlite_schema", [], |row| row.get(0))?;
            if objects != 0 {
                return Err(Error::Foreign);
            }
            tx.pragma_update(None, "application_id", APP)?;
            tx.pragma_update(None, "user_version", VERSION)?;
            tx.execute_batch(
                "CREATE TABLE checkpoint(
                   id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL,
                   data BLOB NOT NULL, crc INTEGER NOT NULL);
                 CREATE TABLE records(
                   kind INTEGER NOT NULL CHECK(kind IN (1,2)), slot INTEGER NOT NULL,
                   data BLOB NOT NULL, crc INTEGER NOT NULL, PRIMARY KEY(kind,slot)) WITHOUT ROWID;")?;
            let brain = Brain::new(dimension);
            let data = core(&brain)?;
            tx.execute(
                "INSERT INTO checkpoint VALUES(1,0,?1,?2)",
                params![&data, checksum(0, 0, &data)],
            )?;
            (0, brain)
        } else {
            restore(&tx)?
        };
        if brain.dimension() != dimension {
            return Err(Error::Dimension {
                expected: brain.dimension(),
                actual: dimension,
            });
        }
        tx.commit()?;
        brain.memory.dirty = Some(Default::default());
        brain.knowledge.dirty = Some(Default::default());
        Ok((Self { db, revision }, brain))
    }

    /// The runtime drops the in-memory branch on any error; never acknowledge
    /// an event if the storage transaction was rolled back.
    pub(crate) fn commit(&mut self, brain: &mut Brain) -> Result<()> {
        brain.knowledge.revise(usize::MAX);
        let next = self
            .revision
            .checked_add(1)
            .ok_or(Error::Invalid("revision overflow"))?;
        let data = core(brain)?;
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        check_format(&tx)?;
        let updated = tx.execute(
            "UPDATE checkpoint SET revision=?1,data=?2,crc=?3 WHERE id=1 AND revision=?4",
            params![next, &data, checksum(0, next, &data), self.revision],
        )?;
        if updated != 1 {
            return Err(Error::Conflict);
        }
        write_changes(
            &tx,
            EPISODE,
            brain.memory.episodes(),
            brain.memory.dirty.as_ref().unwrap(),
        )?;
        write_changes(
            &tx,
            BELIEF,
            brain.knowledge.beliefs(),
            brain.knowledge.dirty.as_ref().unwrap(),
        )?;
        tx.commit()?;
        self.revision = next;
        brain.memory.dirty.as_mut().unwrap().clear();
        brain.knowledge.dirty.as_mut().unwrap().clear();
        Ok(())
    }
}
