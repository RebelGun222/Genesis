use genesis::{
    memory::WINDOW,
    runtime::{self, SubmitError},
    storage, Brain,
};
use rusqlite::Connection;
use std::time::Duration;

fn run(f: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(f);
}

#[test]
fn old_signed_cue_survives_eviction_rehearsal_and_restart() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("cue.db");
        let (tx, worker) = runtime::spawn_persistent(&db, 2, 1).await.unwrap();
        let ancient = tx.observe("early".into(), vec![1., 0.], 1.).await.unwrap();
        for _ in 0..WINDOW + 5 {
            tx.observe("opposite".into(), vec![-1., 0.], 0.)
                .await
                .unwrap();
        }
        drop(tx);
        let before = worker.await.unwrap().unwrap();
        assert_eq!(before.memory().total(), WINDOW + 6);
        assert_eq!(before.memory().episodes().len(), WINDOW);
        assert!(before
            .memory()
            .episodes()
            .iter()
            .all(|e| e.event == "opposite"));
        let mut active = storage::load_active(&db).unwrap();
        let mut full = storage::load(&db).unwrap();
        assert_eq!(active.memory().resident(), before.memory().resident());
        let x = [1., 0.1];
        assert_eq!(active.predict(&x), full.predict(&x));
        let (tx, worker) = runtime::spawn_persistent(&db, 2, 1).await.unwrap();
        let a = tx.observe("new".into(), x.to_vec(), 0.9).await.unwrap();
        let b = full.experience("new", &x, 0.9);
        assert_eq!(a.recalled, Some(ancient.episode_id));
        assert_eq!(a.prediction.to_bits(), b.prediction.to_bits());
        drop(tx);
        worker.await.unwrap().unwrap();
        let saved = storage::load(&db).unwrap();
        assert_eq!(saved.memory().episodes()[0].repetitions, 2);
        assert_eq!(saved.memory().episodes(), full.memory().episodes());
        assert_eq!(saved.knowledge().beliefs(), full.knowledge().beliefs());
    });
}

#[test]
fn archive_search_finds_unpinned_record_and_checks_corruption_on_demand() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("deep.db");
        let (tx, worker) = runtime::spawn_persistent(&db, 2, 1).await.unwrap();
        tx.observe("first".into(), vec![1., 0.1], 1.).await.unwrap();
        tx.observe("other".into(), vec![0.1, 1.], 1.).await.unwrap();
        let wanted = tx
            .observe("halfway".into(), vec![1., 1.], 0.)
            .await
            .unwrap();
        for _ in 0..WINDOW + 4 {
            tx.observe("other".into(), vec![0.1, 1.], 0.).await.unwrap();
        }
        drop(tx);
        worker.await.unwrap().unwrap();
        let active = storage::load_active(&db).unwrap();
        assert!(active.memory().resident() < active.memory().total());
        let before = std::fs::read(&db).unwrap();
        let hit = storage::search(&db, &[1., 0.95]).unwrap().unwrap();
        assert_eq!(hit.episode.id, wanted.episode_id);
        assert!(hit.similarity > 0.99);
        assert!(storage::search(&db, &[-1., -1.]).unwrap().is_none());
        assert!(storage::search(&db, &[0., 0.]).unwrap().is_none());
        assert!(storage::search(&db, &[1.]).is_err());
        assert!(storage::search(&db, &[1., f32::NAN]).is_err());
        assert_eq!(std::fs::read(&db).unwrap(), before);
        // Only a genuinely cold slot can be corrupt without failing active open.
        Connection::open(&db)
            .unwrap()
            .execute("UPDATE records SET data=X'00' WHERE kind=1 AND slot=2", [])
            .unwrap();
        assert!(storage::load_active(&db).is_ok());
        assert!(storage::search(&db, &[1., 1.]).is_err());
        assert!(storage::load(&db).is_err());
    });
}

#[test]
fn bounded_memory_matches_uninterrupted_reference_through_multiple_restarts() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("stream.db");
        let mut control = Brain::new(4);
        let mut seed = 41_u32;
        for _ in 0..4 {
            let (tx, worker) = runtime::spawn_persistent(&db, 4, 3).await.unwrap();
            for _ in 0..43 {
                let x = std::array::from_fn::<_, 4, _>(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 29) as f32 - 4.) / 4.
                });
                let y = x[0] * x[3];
                let a = tx.observe("stream".into(), x.to_vec(), y).await.unwrap();
                let b = control.experience("stream", &x, y);
                assert_eq!(a.prediction.to_bits(), b.prediction.to_bits());
                assert_eq!(a.recalled, b.recalled);
            }
            drop(tx);
            let active = worker.await.unwrap().unwrap();
            assert!(active.memory().resident() <= WINDOW + 7 * 4);
            assert_eq!(active.memory().total(), control.memory().total());
        }
        let saved = storage::load(db).unwrap();
        assert_eq!(control.memory().episodes(), saved.memory().episodes());
        assert_eq!(control.knowledge().beliefs(), saved.knowledge().beliefs());
    });
}

#[test]
fn review_finds_a_distant_relationship_without_counting_it_as_evidence() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("review.db");
        let (tx, worker) = runtime::spawn_persistent(&db, 3, 1).await.unwrap();
        let a = tx.observe("A".into(), vec![1., 1., 0.], 0.8).await.unwrap();
        for _ in 0..WINDOW + 1 {
            tx.observe("noise".into(), vec![0., 0., 1.], 0.)
                .await
                .unwrap();
        }
        let b = tx
            .observe("B".into(), vec![1., 0.9, 0.], 0.8)
            .await
            .unwrap();
        let mut before = storage::load(&db).unwrap();
        let reviews = tx.consolidate().await.unwrap();
        assert_eq!(reviews.len(), storage::REVIEW_BATCH);
        assert_eq!(reviews[0].episode_id, a.episode_id);
        assert_eq!(reviews[0].related_episode, Some(b.episode_id));
        assert_eq!(reviews[0].original_abs_error, 0.8);
        assert!(reviews[0].current_abs_error.is_finite());
        assert!(reviews[1..].iter().all(|r| r.related_episode.is_none()));
        drop(tx);
        worker.await.unwrap().unwrap();
        assert_eq!(storage::reviews(&db).unwrap().1, reviews);
        let (tx, worker) = runtime::spawn_persistent(&db, 3, 1).await.unwrap();
        let mut count = reviews.len();
        loop {
            let batch = tx.consolidate().await.unwrap();
            if batch.is_empty() {
                break;
            }
            assert_eq!(batch[0].episode_id, before.memory().episodes()[count].id);
            count += batch.len();
        }
        assert_eq!(count, before.memory().total());
        assert_eq!(storage::reviews(&db).unwrap().0, count);
        assert_eq!(
            storage::review(&db, a.episode_id).unwrap().as_ref(),
            Some(&reviews[0])
        );
        assert_eq!(storage::review(&db, 99999).unwrap(), None);
        assert!(tx.consolidate().await.unwrap().is_empty());
        drop(tx);
        worker.await.unwrap().unwrap();
        let mut after = storage::load(&db).unwrap();
        assert_eq!(after.memory().episodes(), before.memory().episodes());
        assert_eq!(after.memory().tick(), before.memory().tick());
        assert_eq!(after.knowledge().beliefs(), before.knowledge().beliefs());
        assert_eq!(after.predict(&[1., 1., 0.]), before.predict(&[1., 1., 0.]));
    });
}

#[test]
fn idle_review_wakes_when_data_arrives_and_stops_with_channel() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("idle.db");
        assert!(runtime::spawn_consolidating(&db, 1, 1, Duration::ZERO)
            .await
            .is_err());
        let (tx, worker) = runtime::spawn_consolidating(&db, 1, 1, Duration::from_millis(10))
            .await
            .unwrap();
        for count in 1..=2 {
            tx.observe("idle".into(), vec![1.], 0.8).await.unwrap();
            tokio::time::timeout(Duration::from_secs(8), async {
                while storage::reviews(&db).unwrap().0 != count {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
        }
        drop(tx);
        let brain = worker.await.unwrap().unwrap();
        assert_eq!(brain.memory().total(), 2);
        assert_eq!(storage::reviews(&db).unwrap().0, 2);
        let (tx, worker) = runtime::spawn(Brain::new(1), 1);
        assert_eq!(tx.consolidate().await, Err(SubmitError::NoArchive));
        drop(tx);
        worker.await.unwrap();
    });
}

#[test]
fn failed_review_batch_does_not_skip_episodes_or_overwrite_training() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("rollback.db");
        let (tx, worker) = runtime::spawn_persistent(&db, 1, 1).await.unwrap();
        for _ in 0..3 {
            tx.observe("A".into(), vec![1.], 0.6).await.unwrap();
        }
        let con = Connection::open(&db).unwrap();
        con.execute_batch(
            "CREATE TRIGGER stop_review BEFORE INSERT ON reviews WHEN NEW.slot=1
                          BEGIN SELECT RAISE(ABORT,'forced review failure'); END;",
        )
        .unwrap();
        assert!(matches!(
            tx.consolidate().await,
            Err(SubmitError::Storage(_))
        ));
        assert!(worker.await.unwrap().is_err());
        assert_eq!(storage::reviews(&db).unwrap().0, 0);
        assert_eq!(storage::load(&db).unwrap().memory().total(), 3);
        con.execute_batch("DROP TRIGGER stop_review").unwrap();
        let (tx, worker) = runtime::spawn_persistent(&db, 1, 1).await.unwrap();
        assert_eq!(tx.consolidate().await.unwrap().len(), 3);
        drop(tx);
        worker.await.unwrap().unwrap();
    });
}

#[test]
fn verify_checks_posting_lists_and_the_entire_review_log() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("integrity.db");
        let (tx, worker) = runtime::spawn_persistent(&db, 1, 1).await.unwrap();
        for _ in 0..10 {
            tx.observe("A".into(), vec![1.], 0.5).await.unwrap();
        }
        tx.consolidate().await.unwrap();
        tx.consolidate().await.unwrap();
        drop(tx);
        worker.await.unwrap().unwrap();
        let con = Connection::open(&db).unwrap();
        con.execute("DELETE FROM cues WHERE slot=0", []).unwrap();
        assert!(storage::load(&db).is_err());
        con.execute("INSERT INTO cues VALUES(0,0)", []).unwrap();
        assert!(storage::load(&db).is_ok());
        con.execute("UPDATE reviews SET data=X'00' WHERE slot=0", [])
            .unwrap();
        assert!(storage::load(&db).is_err());
        assert!(storage::review(&db, 1).is_err());
    });
}
