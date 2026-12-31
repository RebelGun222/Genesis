//! Optional SQLite v2 extension. Old episodes never become transitions by inference.
use super::*;
use crate::world::{topic, Transition, ACTIONS, DIM, HISTORY, STATES};

const STEP: i64 = 5;
fn pair(t: Transition) -> i64 {
    i64::from(t.state) * i64::from(ACTIONS) + i64::from(t.action)
}

pub(super) fn write(tx: &Transaction<'_>, slot: usize, t: Transition) -> Result<()> {
    tx.execute_batch("CREATE TABLE IF NOT EXISTS world_steps_v1(
        slot INTEGER PRIMARY KEY, pair INTEGER NOT NULL, data BLOB NOT NULL, crc INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS world_tail_v1 ON world_steps_v1(pair,slot DESC);
        CREATE TABLE IF NOT EXISTS world_pairs_v1(pair INTEGER PRIMARY KEY, n INTEGER NOT NULL, latest INTEGER NOT NULL);")?;
    let data = encode(&t)?;
    let slot = slot as i64;
    tx.execute(
        "INSERT INTO world_steps_v1 VALUES(?1,?2,?3,?4)",
        params![slot, pair(t), &data, checksum(STEP, slot, &data)],
    )?;
    tx.execute(
        "INSERT INTO world_pairs_v1 VALUES(?1,1,?2) ON CONFLICT(pair)
                DO UPDATE SET n=n+1,latest=excluded.latest",
        params![pair(t), slot],
    )?;
    Ok(())
}

pub(super) fn restore(tx: &Transaction<'_>, brain: &mut Brain, full: bool) -> Result<()> {
    let tables: i64 = tx.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE type='table'
        AND name IN ('world_steps_v1','world_pairs_v1')",
        [],
        |row| row.get(0),
    )?;
    if tables == 0 {
        return Ok(());
    }
    if tables != 2 || brain.dimension() != DIM {
        return Err(Error::Invalid("world schema"));
    }
    let mut pairs = tx.prepare("SELECT pair,n,latest FROM world_pairs_v1")?;
    let mut tail = tx.prepare(
        "SELECT slot,data,crc FROM world_steps_v1 WHERE pair=?1 ORDER BY slot DESC LIMIT ?2",
    )?;
    let mut total = 0i64;
    let mut rows = pairs.query([])?;
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let n: i64 = row.get(1)?;
        let latest: i64 = row.get(2)?;
        if !(0..i64::from(STATES) * i64::from(ACTIONS)).contains(&id)
            || n <= 0
            || n > brain.memory.total() as i64 - total
        {
            return Err(Error::Invalid("world pair"));
        }
        total += n;
        let count = if full { n } else { n.min(HISTORY as i64) };
        let mut steps = tail.query(params![id, if full { -1 } else { HISTORY as i64 }])?;
        let mut recent = Vec::new();
        let mut seen = 0;
        while let Some(step) = steps.next()? {
            let slot: i64 = step.get(0)?;
            let data: Vec<u8> = step.get(1)?;
            let crc: u32 = step.get(2)?;
            if !(0..brain.memory.total() as i64).contains(&slot)
                || (seen == 0 && slot != latest)
                || checksum(STEP, slot, &data) != crc
            {
                return Err(Error::Invalid("world step checksum or slot"));
            }
            let slot = slot as usize;
            let t: Transition = decode(&data)?;
            if t.validate().is_err() || pair(t) != id {
                return Err(Error::Invalid("world step"));
            }
            let archived;
            let e = if let Some(e) = brain.memory.at(slot) {
                e
            } else {
                archived = read_episode(tx, slot, brain)?;
                &archived
            };
            if e.event != topic(t.state, t.action)
                || e.features != t.input()
                || e.observation != t.reward
            {
                return Err(Error::Invalid("world episode"));
            }
            if seen < HISTORY as i64 {
                recent.push((slot, t))
            }
            seen += 1;
        }
        if seen != count {
            return Err(Error::Invalid("world pair count"));
        }
        for (slot, t) in recent.into_iter().rev() {
            brain.world.record(slot, t);
        }
    }
    if full {
        let n: i64 = tx.query_row("SELECT count(*) FROM world_steps_v1", [], |row| row.get(0))?;
        if total != n {
            return Err(Error::Invalid("world archive count"));
        }
    }
    Ok(())
}
