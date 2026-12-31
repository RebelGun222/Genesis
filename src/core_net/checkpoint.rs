//! Store the whole learner in one SQLite transaction, separate from the Brain database.
use super::{Corpus, Error, Model, Result};
use rusqlite::{Connection, OpenFlags, TransactionBehavior};
use std::path::Path;
const APP: i64 = 0x474e4331;
const VERSION: i64 = 1;

fn read(db: &Connection) -> Result<Model> {
    let app: i64 = db.query_row("PRAGMA application_id", [], |r| r.get(0))?;
    let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if (app, version) != (APP, VERSION) {
        return Err(Error::Checkpoint);
    }
    let (b, crc): (Vec<u8>, u32) = db.query_row(
        "SELECT payload,crc FROM learner WHERE id=1 AND length(payload) BETWEEN 1 AND 524288",
        [],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    if crc32fast::hash(&b) != crc {
        return Err(Error::Checkpoint);
    }
    let (model, rest) = postcard::take_from_bytes::<Model>(&b).map_err(|_| Error::Checkpoint)?;
    if !rest.is_empty() || !model.valid() {
        return Err(Error::Checkpoint);
    }
    Ok(model)
}
pub fn load(path: impl AsRef<Path>) -> Result<Model> {
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    read(&db)
}
pub fn fit(
    path: impl AsRef<Path>,
    data: &Corpus,
    updates: usize,
    seed: Option<u64>,
) -> Result<Model> {
    let path = path.as_ref();
    if path.as_os_str().is_empty() || path == Path::new(":memory:") {
        return Err(Error::Checkpoint);
    }
    if !(1..=4096).contains(&updates) {
        return Err(Error::Budget);
    }
    let new = !path.try_exists()?;
    let fresh = if new {
        Some(Model::new(data, seed.unwrap_or(1))?)
    } else {
        None
    };
    let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE;
    if new {
        flags |= OpenFlags::SQLITE_OPEN_CREATE;
    }
    let mut db = Connection::open_with_flags(path, flags)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // BEGIN IMMEDIATE can already allocate a header page on an empty database.
    let mut model = if let Some(model) = fresh {
        let empty:bool=tx.query_row("SELECT NOT EXISTS(SELECT 1 FROM sqlite_schema) AND (SELECT application_id FROM pragma_application_id)=0 AND (SELECT user_version FROM pragma_user_version)=0",[],|r|r.get(0))?;
        if !empty {
            return Err(Error::Checkpoint);
        }
        tx.pragma_update(None, "application_id", APP)?;
        tx.pragma_update(None, "user_version", VERSION)?;
        tx.execute_batch("CREATE TABLE learner(id INTEGER PRIMARY KEY CHECK(id=1), payload BLOB NOT NULL, crc INTEGER NOT NULL)")?;
        model
    } else {
        let model = read(&tx)?;
        if seed.is_some() {
            return Err(Error::Resume);
        }
        model
    };
    model.train(data, updates)?;
    let b = postcard::to_allocvec(&model).map_err(|_| Error::Checkpoint)?;
    tx.execute(
        "INSERT OR REPLACE INTO learner VALUES(1,?1,?2)",
        rusqlite::params![b, crc32fast::hash(&b)],
    )?;
    tx.commit()?;
    Ok(model)
}
