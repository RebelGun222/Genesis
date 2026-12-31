//! SQLite format v2 with transactional migration from v1. Acknowledged mutations have one common transaction boundary.
//! The header covers all model state except scratch buffers and indexed records.
mod dynamics;
pub mod training;
use crate::{
    brain::Model,
    consolidation::{key, similarity, Index, Review},
    delta::salient,
    memory::WINDOW,
    motivation::Audit,
    Belief, Brain, Episode, Knowledge, Memory,
};
use rusqlite::{params, Connection, OpenFlags, Transaction, TransactionBehavior};
use serde::{de::DeserializeOwned, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

const APP: i32 = 0x47454e53; // GENS
const VERSION: i32 = 2;
const REVIEW: i64 = 3;
const AUDIT: i64 = 4;
const PRIORITIES: i64 = 6;
const ARCHIVE_SCHEMA: &str = "
    CREATE TABLE cues(cue INTEGER NOT NULL,slot INTEGER NOT NULL,
                      PRIMARY KEY(cue,slot)) WITHOUT ROWID;
    CREATE TABLE reviews(slot INTEGER PRIMARY KEY,episode INTEGER NOT NULL UNIQUE,
        data BLOB NOT NULL,crc INTEGER NOT NULL);";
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

fn write_changes<'a, T: Serialize + 'a>(
    tx: &Transaction<'_>,
    kind: i64,
    value: impl Fn(usize) -> Option<&'a T>,
    changed: &std::collections::BTreeSet<usize>,
) -> Result<()> {
    let mut insert = tx.prepare_cached(
        "INSERT INTO records(kind,slot,data,crc) VALUES(?1,?2,?3,?4)
         ON CONFLICT(kind,slot) DO UPDATE SET data=excluded.data, crc=excluded.crc",
    )?;
    for &slot in changed {
        let data = encode(value(slot).ok_or(Error::Invalid("missing dirty record"))?)?;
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
        brain.memory().total(),
        brain.knowledge().beliefs().len(),
        &brain.model,
        brain.memory().tick(),
        &brain.index,
    ))
}

fn check_format(tx: &Transaction<'_>) -> Result<i32> {
    let app: i32 = tx.query_row("PRAGMA application_id", [], |row| row.get(0))?;
    if app != APP {
        return Err(Error::Foreign);
    }
    let version: i32 = tx.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if !matches!(version, 1 | VERSION) {
        return Err(Error::Version(version));
    }
    Ok(version)
}

fn check_episode(e: &Episode, brain: &Brain) -> Result<()> {
    if e.id == 0
        || e.id > e.last_access_tick
        || e.last_access_tick > brain.memory.tick()
        || e.repetitions == 0
        || e.features.len() != brain.dimension()
        || !e.features.iter().all(|v| v.abs() <= 1.)
        || ![e.expectation, e.observation].iter().all(|v| v.abs() <= 1.)
        || !(0.0..=1.0).contains(&e.importance)
        || e.belief_id.is_none()
        || e.belief_id != brain.knowledge.find(&e.event)
        || e.hypotheses
            .iter()
            .any(|&id| id >= brain.knowledge.beliefs().len())
    {
        return Err(Error::Invalid("episode metadata"));
    }
    Ok(())
}

fn read_episode(tx: &Transaction<'_>, slot: usize, brain: &Brain) -> Result<Episode> {
    let mut statement =
        tx.prepare_cached("SELECT data,crc FROM records WHERE kind=1 AND slot=?1")?;
    let (data, crc): (Vec<u8>, u32) =
        statement.query_row([slot as i64], |row| Ok((row.get(0)?, row.get(1)?)))?;
    if checksum(EPISODE, slot as i64, &data) != crc {
        return Err(Error::Invalid("episode checksum"));
    }
    let episode = decode(&data)?;
    check_episode(&episode, brain)?;
    Ok(episode)
}

fn index_episode(tx: &Transaction<'_>, slot: usize, e: &Episode, cues: &[usize]) -> Result<()> {
    let mut query = tx.prepare_cached("INSERT INTO cues(cue,slot) VALUES(?1,?2)")?;
    for &i in cues {
        query.execute(params![key(i, e.features[i]) as i64, slot as i64])?;
    }
    Ok(())
}

fn restore(tx: &Transaction<'_>, full: bool, upgrade: bool) -> Result<(i64, Brain)> {
    let version = check_format(tx)?;
    let (revision, data, crc): (i64, Vec<u8>, u32) = tx.query_row(
        "SELECT revision,data,crc FROM checkpoint WHERE id=1",
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    if revision < 0 || checksum(0, revision, &data) != crc {
        return Err(Error::Invalid("header checksum"));
    }
    let (n, m, model, tick, index): (usize, usize, Model, u64, Option<Index>) = if version == 1 {
        let (n, m, model, tick) = decode(&data)?;
        (n, m, model, tick, None)
    } else {
        let (n, m, model, tick, index) = decode(&data)?;
        (n, m, model, tick, Some(index))
    };
    let mut brain = Brain {
        priorities: Default::default(),
        world: Default::default(),
        model,
        memory: Memory::new(),
        knowledge: Knowledge::default(),
        index: Index::new(0),
    };
    brain.memory.advance(tick);
    if !brain.restore_core()
        || tick > u64::MAX - 2
        || n as u64 > tick
        || brain.recent().iter().flatten().any(|&s| s >= n)
    {
        return Err(Error::Invalid("model dimensions, recall index or clock"));
    }
    let beliefs = read_records::<Belief>(tx, BELIEF, m)?;
    brain.knowledge = Knowledge::from_records(beliefs).ok_or(Error::Invalid("belief graph"))?;
    let migrating = version == 1 && upgrade;
    if migrating {
        tx.execute_batch(ARCHIVE_SCHEMA)?;
    }
    let scan = version == 1 || full;
    let base = if full { 0 } else { n.saturating_sub(WINDOW) };
    brain.memory.base = base;
    brain.memory.bounded = !full;
    let dim = brain.dimension();
    let mut recent = vec![None; dim];
    let mut rebuilt = Index::new(dim);
    // A legacy database needs one streaming pass. A v2 active open reads the
    // tail and individual representatives only, regardless of archive length.
    let mut previous = 0;
    for slot in (if scan { 0 } else { base })..n {
        let e = read_episode(tx, slot, &brain)?;
        if e.id <= previous {
            return Err(Error::Invalid("episode order"));
        }
        previous = e.id;
        let cues = salient(&e.features);
        if scan {
            rebuilt.observe(slot, &e, &cues);
            if migrating {
                index_episode(tx, slot, &e, &cues)?;
            }
        }
        for i in cues {
            recent[i] = Some(slot);
        }
        if slot >= base {
            brain.memory.episodes.push(e);
        }
    }
    if recent
        .iter()
        .zip(brain.recent())
        .any(|(actual, &expected)| *actual != expected.filter(|&s| scan || s >= base))
    {
        return Err(Error::Invalid("recall index"));
    }
    if let Some(index) = index {
        if !index.valid(dim, n) || (full && rebuilt != index) {
            return Err(Error::Invalid("representatives"));
        }
        brain.index = index;
    } else {
        brain.index = rebuilt;
    }
    if base > 0 {
        for slot in brain.pinned_slots().into_iter().filter(|&s| s < base) {
            let e = read_episode(tx, slot, &brain)?;
            brain.memory.pinned.insert(slot, e);
        }
    }
    if scan {
        let count: i64 = tx.query_row("SELECT count(*) FROM records WHERE kind=1", [], |r| {
            r.get(0)
        })?;
        if count != n as i64 {
            return Err(Error::Invalid("record count"));
        }
    }
    dynamics::restore(tx, &mut brain, full)?;
    if tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name='priorities_v1')",
        [],
        |r| r.get::<_, bool>(0),
    )? {
        let (count, bytes, crc): (i64, Vec<u8>, u32) = tx.query_row(
            "SELECT n,data,crc FROM priorities_v1 WHERE id=1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        // A previous binary may have appended episodes without training this layer.
        if !(0..=n as i64).contains(&count) || checksum(PRIORITIES, count, &bytes) != crc {
            return Err(Error::Invalid("priorities checksum or count"));
        }
        brain.priorities = decode(&bytes)?;
        if !brain.priorities.valid(count as usize, m) {
            return Err(Error::Invalid("priorities"));
        }
        if full {
            for (name, p) in brain.priorities() {
                if brain.memory.at(p.last_slot).is_none_or(|e| e.event != name) {
                    return Err(Error::Invalid("priority source"));
                }
            }
        }
    }
    if full && version == VERSION {
        verify_archive(tx, &brain, revision)?;
    }
    if migrating {
        let data = core(&brain)?;
        tx.execute(
            "UPDATE checkpoint SET data=?1,crc=?2 WHERE id=1",
            params![&data, checksum(0, revision, &data)],
        )?;
        tx.pragma_update(None, "user_version", VERSION)?;
    }
    Ok((revision, brain))
}

/// Read the complete committed state without creating a file or rehearsing any episode.
pub fn load(path: impl AsRef<Path>) -> Result<Brain> {
    snapshot(path.as_ref(), |tx| Ok(restore(tx, true, false)?.1))
}

/// Open just the recent window and cue representatives, plus the belief graph.
pub fn load_active(path: impl AsRef<Path>) -> Result<Brain> {
    snapshot(path.as_ref(), |tx| Ok(restore(tx, false, false)?.1))
}

fn snapshot<T>(path: &Path, read: impl Fn(&Transaction<'_>) -> Result<T>) -> Result<T> {
    let run = |flags| {
        let mut db = Connection::open_with_flags(path, flags)?;
        db.pragma_update(None, "query_only", true)?;
        let tx = db.transaction()?;
        let result = read(&tx)?;
        tx.commit()?;
        Ok(result)
    };
    match run(OpenFlags::SQLITE_OPEN_READ_ONLY) {
        // A crash can leave dirty pages on disk. Allow only SQLite's recovery
        // to write them back. Never turn a missing file into a fresh database.
        Err(Error::Sqlite(rusqlite::Error::SqliteFailure(code, _)))
            if code.extended_code.get() == rusqlite::ffi::SQLITE_READONLY_ROLLBACK =>
        {
            run(OpenFlags::SQLITE_OPEN_READ_WRITE)
        }
        result => result,
    }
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
            tx.execute_batch(ARCHIVE_SCHEMA)?;
            let brain = Brain::new(dimension);
            let data = core(&brain)?;
            tx.execute(
                "INSERT INTO checkpoint VALUES(1,0,?1,?2)",
                params![&data, checksum(0, 0, &data)],
            )?;
            (0, brain)
        } else {
            restore(&tx, false, true)?
        };
        if brain.dimension() != dimension {
            return Err(Error::Dimension {
                expected: brain.dimension(),
                actual: dimension,
            });
        }
        tx.commit()?;
        brain.memory.bounded = true;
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
        if check_format(&tx)? != VERSION {
            return Err(Error::Conflict);
        }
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
            |s| brain.memory.at(s),
            brain.memory.dirty.as_ref().unwrap(),
        )?;
        write_changes(
            &tx,
            BELIEF,
            |s| brain.knowledge.beliefs().get(s),
            brain.knowledge.dirty.as_ref().unwrap(),
        )?;
        // Rehearsal changes access statistics only, never the sensory cues.
        if let Some(slot) = brain.memory.total().checked_sub(1) {
            if brain.memory.dirty.as_ref().unwrap().contains(&slot) {
                let e = brain.memory.at(slot).unwrap();
                index_episode(&tx, slot, e, &salient(&e.features))?;
            }
        }
        let n = brain.memory.total() as i64;
        let skills = encode(&brain.priorities)?;
        tx.execute_batch("CREATE TABLE IF NOT EXISTS priorities_v1(
            id INTEGER PRIMARY KEY CHECK(id=1), n INTEGER NOT NULL, data BLOB NOT NULL, crc INTEGER NOT NULL)")?;
        tx.execute(
            "INSERT INTO priorities_v1(id,n,data,crc) VALUES(1,?1,?2,?3)
            ON CONFLICT(id) DO UPDATE SET n=excluded.n,data=excluded.data,crc=excluded.crc",
            params![n, &skills, checksum(PRIORITIES, n, &skills)],
        )?;
        if let Some((slot, t)) = brain.world.pending {
            dynamics::write(&tx, slot, t)?;
        }
        tx.commit()?;
        brain.world.pending = None;
        brain.trim();
        self.revision = next;
        brain.memory.dirty.as_mut().unwrap().clear();
        brain.knowledge.dirty.as_mut().unwrap().clear();
        Ok(())
    }
}

/// A signed feature match. Similarity indicates a candidate association only.
#[derive(Debug)]
pub struct Match {
    pub episode: Episode,
    pub similarity: f32,
}

fn consider(best: &mut Option<Match>, input: &[f32], e: Episode, exclude: Option<&str>) {
    if exclude == Some(&e.event) {
        return;
    }
    let score = similarity(input, &e.features);
    if score >= 0.6
        && best
            .as_ref()
            .is_none_or(|m| score > m.similarity || (score == m.similarity && e.id > m.episode.id))
    {
        *best = Some(Match {
            episode: e,
            similarity: score,
        });
    }
}

/// Search the entire signed cue posting lists, streaming one record at a time.
/// No rehearsal, evidence, logical clock or model changes.
pub fn search(path: impl AsRef<Path>, input: &[f32]) -> Result<Option<Match>> {
    snapshot(path.as_ref(), |tx| {
        let legacy = check_format(tx)? == 1;
        let (_, brain) = restore(tx, false, false)?;
        if input.len() != brain.dimension() {
            return Err(Error::Dimension {
                expected: brain.dimension(),
                actual: input.len(),
            });
        }
        if !input.iter().all(|v| v.abs() <= 1.) {
            return Err(Error::Invalid("invalid cue"));
        }
        let mut best = None;
        let cues = salient(input);
        if cues.is_empty() {
            return Ok(None);
        }
        let keys: Vec<i64> = cues.iter().map(|&i| key(i, input[i]) as i64).collect();
        if legacy {
            // A read-only v1 database has no posting lists yet.
            for slot in 0..brain.memory.total() {
                let e = read_episode(tx, slot, &brain)?;
                if salient(&e.features)
                    .into_iter()
                    .any(|i| keys.contains(&(key(i, e.features[i]) as i64)))
                {
                    consider(&mut best, input, e, None);
                }
            }
        } else {
            // Each candidate belongs to its first shared key, avoiding an unbounded seen set.
            let mut query =
                tx.prepare_cached("SELECT slot FROM cues WHERE cue=?1 ORDER BY slot")?;
            for (pos, &cue) in keys.iter().enumerate() {
                let mut rows = query.query([cue])?;
                while let Some(row) = rows.next()? {
                    let slot: i64 = row.get(0)?;
                    let e = read_episode(tx, slot as usize, &brain)?;
                    if salient(&e.features)
                        .into_iter()
                        .any(|i| keys[..pos].contains(&(key(i, e.features[i]) as i64)))
                    {
                        continue;
                    }
                    consider(&mut best, input, e, None);
                }
            }
        }
        Ok(best)
    })
}

// Limit background work even when millions of episodes share a feature.
// Search neighbours in time, as well as examples distant from the reviewed slot.
fn related(tx: &Transaction<'_>, brain: &Brain, slot: usize, e: &Episode) -> Result<Option<u64>> {
    let mut candidates = BTreeSet::new();
    for i in salient(&e.features) {
        let cue = key(i, e.features[i]);
        candidates.extend(brain.index.candidates(cue));
        for sql in [
            "SELECT slot FROM cues WHERE cue=?1 AND slot<?2 ORDER BY slot DESC LIMIT 4",
            "SELECT slot FROM cues WHERE cue=?1 AND slot>?2 ORDER BY slot ASC LIMIT 4",
            "SELECT slot FROM cues WHERE cue=?1 AND slot>?2 ORDER BY slot DESC LIMIT 4",
        ] {
            let mut query = tx.prepare_cached(sql)?;
            let mut rows = query.query(params![cue as i64, slot as i64])?;
            while let Some(row) = rows.next()? {
                candidates.insert(row.get::<_, i64>(0)? as usize);
            }
        }
    }
    candidates.remove(&slot);
    let mut best = None;
    for s in candidates {
        let other = read_episode(tx, s, brain)?;
        consider(&mut best, &e.features, other, Some(&e.event));
    }
    Ok(best.map(|m| m.episode.id))
}

pub const REVIEW_BATCH: usize = 8;

impl Store {
    /// Review each historical prediction once. The journal and progress are
    /// the same rows, so there is no separate cursor to lose across a crash.
    pub(crate) fn consolidate(&mut self, brain: &mut Brain) -> Result<Vec<Review>> {
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let revision: i64 =
            tx.query_row("SELECT revision FROM checkpoint WHERE id=1", [], |row| {
                row.get(0)
            })?;
        if check_format(&tx)? != VERSION || revision != self.revision {
            return Err(Error::Conflict);
        }
        let start: i64 =
            tx.query_row("SELECT COALESCE(MAX(slot)+1,0) FROM reviews", [], |row| {
                row.get(0)
            })?;
        let start = start as usize;
        if start > brain.memory.total() {
            return Err(Error::Invalid("review cursor"));
        }
        let end = brain.memory.total().min(start.saturating_add(REVIEW_BATCH));
        let mut reviews = Vec::new();
        let mut batch = Vec::new();
        for slot in start..end {
            let episode = read_episode(&tx, slot, brain)?;
            let mut report = brain.review(&episode, revision);
            report.related_episode = related(&tx, brain, slot, &episode)?;
            let data = encode(&report)?;
            tx.execute(
                "INSERT INTO reviews(slot,episode,data,crc) VALUES(?1,?2,?3,?4)",
                params![
                    slot as i64,
                    episode.id as i64,
                    &data,
                    checksum(REVIEW, slot as i64, &data)
                ],
            )?;
            batch.push(episode);
            reviews.push(report);
        }
        if let Some(audit) = brain.audit(&batch, revision) {
            // Optional extension: old v2 readers ignore it, old databases open
            // without any schema writes until a review actually takes place.
            tx.execute_batch(
                "CREATE TABLE IF NOT EXISTS focus_v1(
                id INTEGER PRIMARY KEY CHECK(id=1), data BLOB NOT NULL, crc INTEGER NOT NULL)",
            )?;
            let data = encode(&audit)?;
            tx.execute(
                "INSERT INTO focus_v1 VALUES(1,?1,?2)
                ON CONFLICT(id) DO UPDATE SET data=excluded.data,crc=excluded.crc",
                params![&data, checksum(AUDIT, 1, &data)],
            )?;
        }
        tx.commit()?;
        Ok(reviews)
    }
}

/// Number of completed reviews and the most recent batch, in chronological order.
pub fn reviews(path: impl AsRef<Path>) -> Result<(usize, Vec<Review>)> {
    snapshot(path.as_ref(), |tx| {
        if check_format(tx)? == 1 {
            return Ok((0, vec![]));
        }
        let mut query =
            tx.prepare("SELECT slot,data,crc,episode FROM reviews ORDER BY slot DESC LIMIT ?1")?;
        let mut rows = query.query([REVIEW_BATCH as i64])?;
        let mut count = 0;
        let mut reports = Vec::new();
        while let Some(row) = rows.next()? {
            let (slot, report) = read_review(row)?;
            if reports.is_empty() {
                count = slot + 1;
            }
            if slot + 1 + reports.len() != count {
                return Err(Error::Invalid("review order"));
            }
            reports.push(report);
        }
        reports.reverse();
        Ok((count, reports))
    })
}

fn read_review(row: &rusqlite::Row<'_>) -> Result<(usize, Review)> {
    let slot: i64 = row.get(0)?;
    let data: Vec<u8> = row.get(1)?;
    if slot < 0 || checksum(REVIEW, slot, &data) != row.get::<_, u32>(2)? {
        return Err(Error::Invalid("review checksum"));
    }
    let report: Review = decode(&data)?;
    if report.episode_id as i64 != row.get::<_, i64>(3)? {
        return Err(Error::Invalid("review identity"));
    }
    Ok((slot as usize, report))
}

/// Read an earlier review by the logical episode ID, not its storage slot.
pub fn review(path: impl AsRef<Path>, id: u64) -> Result<Option<Review>> {
    snapshot(path.as_ref(), |tx| {
        if check_format(tx)? == 1 {
            return Ok(None);
        }
        let mut query = tx.prepare("SELECT slot,data,crc,episode FROM reviews WHERE episode=?1")?;
        let mut rows = query.query([id as i64])?;
        rows.next()?
            .map(|row| read_review(row).map(|(_, report)| report))
            .transpose()
    })
}

/// Latest extra check, separate from observations, beliefs and model weights.
pub fn last_audit(path: impl AsRef<Path>) -> Result<Option<Audit>> {
    snapshot(path.as_ref(), |tx| {
        check_format(tx)?;
        read_audit(tx)
    })
}

fn read_audit(tx: &Transaction<'_>) -> Result<Option<Audit>> {
    let present: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='focus_v1')",
        [],
        |r| r.get(0),
    )?;
    if !present {
        return Ok(None);
    }
    let (data, crc): (Vec<u8>, u32) =
        tx.query_row("SELECT data,crc FROM focus_v1 WHERE id=1", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?;
    if checksum(AUDIT, 1, &data) != crc {
        return Err(Error::Invalid("audit checksum"));
    }
    Ok(Some(decode(&data)?))
}

fn verify_archive(tx: &Transaction<'_>, brain: &Brain, revision: i64) -> Result<()> {
    if let Some(audit) = read_audit(tx)? {
        let find = |id| {
            brain
                .memory
                .episodes()
                .binary_search_by_key(&id, |e| e.id)
                .ok()
                .and_then(|slot| brain.memory.at(slot))
        };
        if !(0..=revision).contains(&audit.revision)
            || find(audit.episode).is_none_or(|e| e.event != audit.choice.topic)
            || audit
                .counterexample
                .is_some_and(|id| id == audit.episode || find(id).is_none())
        {
            return Err(Error::Invalid("audit references"));
        }
    }
    let mut statement = tx.prepare("SELECT cue,slot FROM cues")?;
    let mut rows = statement.query([])?;
    let mut expected = brain
        .memory
        .episodes()
        .iter()
        .map(|e| salient(&e.features).len())
        .sum::<usize>();
    while let Some(row) = rows.next()? {
        let cue: i64 = row.get(0)?;
        let slot: i64 = row.get(1)?;
        let e = brain
            .memory
            .at(slot as usize)
            .ok_or(Error::Invalid("cue slot"))?;
        if expected == 0
            || !salient(&e.features)
                .into_iter()
                .any(|i| key(i, e.features[i]) as i64 == cue)
        {
            return Err(Error::Invalid("cue index"));
        }
        expected -= 1;
    }
    if expected != 0 {
        return Err(Error::Invalid("incomplete cue index"));
    }
    let mut statement = tx.prepare("SELECT slot,data,crc,episode FROM reviews ORDER BY slot")?;
    let mut rows = statement.query([])?;
    let mut next = 0;
    while let Some(row) = rows.next()? {
        let (slot, report) = read_review(row)?;
        if slot != next
            || brain.memory.at(slot).map(|e| e.id) != Some(report.episode_id)
            || !(0..=revision).contains(&report.revision)
            || report.related_episode.is_some_and(|id| {
                id == report.episode_id
                    || brain
                        .memory
                        .episodes()
                        .binary_search_by_key(&id, |e| e.id)
                        .is_err()
            })
        {
            return Err(Error::Invalid("review references"));
        }
        next += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_snapshot_is_read_only_until_a_successful_writable_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v1.db");
        let (mut store, mut brain) = Store::open(&path, 2).unwrap();
        let mut reference = Brain::new(2);
        for i in 0..WINDOW + 7 {
            let x = if i == 0 { [1., 0.] } else { [0., 1.] };
            reference.experience("legacy", &x, 0.7);
            brain.experience("legacy", &x, 0.7);
            store.commit(&mut brain).unwrap();
        }
        let v1 = encode(&(
            brain.memory.total(),
            brain.knowledge.beliefs().len(),
            &brain.model,
            brain.memory.tick(),
        ))
        .unwrap();
        store
            .db
            .execute(
                "UPDATE checkpoint SET data=?1,crc=?2",
                params![&v1, checksum(0, store.revision, &v1)],
            )
            .unwrap();
        store
            .db
            .execute_batch("DROP TABLE cues; DROP TABLE reviews; PRAGMA user_version=1;")
            .unwrap();
        drop(store);
        let before = std::fs::read(&path).unwrap();
        assert_eq!(
            load(&path).unwrap().memory.episodes(),
            reference.memory.episodes()
        );
        assert_eq!(search(&path, &[1., 0.]).unwrap().unwrap().episode.id, 1);
        assert!(matches!(
            Store::open(&path, 3),
            Err(Error::Dimension { .. })
        ));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let (store, mut active) = Store::open(&path, 2).unwrap();
        assert_eq!(
            store
                .db
                .query_row("PRAGMA user_version", [], |r| r.get::<_, i32>(0))
                .unwrap(),
            VERSION
        );
        assert!(active.memory.resident() < active.memory.total());
        assert_eq!(active.predict(&[1., 0.]), reference.predict(&[1., 0.]));
        assert_eq!(
            load(&path).unwrap().memory.episodes(),
            reference.memory.episodes()
        );
        assert_eq!(search(&path, &[1., 0.]).unwrap().unwrap().episode.id, 1);
    }
}
