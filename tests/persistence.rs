use genesis::{
    runtime::{self, SubmitError},
    storage, Brain, InputError, Origin,
};
use rusqlite::Connection;
use std::process::Command;

fn run(f: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(f);
}

#[test]
fn restored_brain_continues_bit_for_bit_like_uninterrupted_learning() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("память с пробелами.sqlite3");
        let (tx, worker) = runtime::spawn_persistent(&path, 4, 2).await.unwrap();
        let mut reference = Brain::new(4);
        for i in 0..15 {
            let input = [1., 0.9, 0., -0.5];
            let y = if i < 10 { 0.7 } else { -0.4 };
            let report = tx
                .observe("дождь".to_owned(), input.to_vec(), y)
                .await
                .unwrap();
            let control = reference.experience("дождь", &input, y);
            assert_eq!(report.prediction.to_bits(), control.prediction.to_bits());
        }
        let root = reference.knowledge().find("coactive(0,1)").unwrap();
        let child = tx.derive("B".into(), vec![root]).await.unwrap();
        reference
            .knowledge_mut()
            .remember("B", Origin::Derived(vec![root]));
        for sign in [1., -1.] {
            tx.evidence(root, "sensor".into(), sign).await.unwrap();
            reference.knowledge_mut().evidence(root, "sensor", sign);
            reference.knowledge_mut().revise(usize::MAX);
        }
        // A separate connection must see the acknowledged update even while the worker is live.
        let saved = storage::load(&path).unwrap();
        assert_eq!(
            saved.knowledge().beliefs()[child].history,
            reference.knowledge().beliefs()[child].history
        );
        assert_eq!(saved.memory().episodes(), reference.memory().episodes());
        assert_eq!(saved.memory().tick(), reference.memory().tick());
        assert_eq!(
            saved.associations().link_weight(0, 1),
            reference.associations().link_weight(0, 1)
        );
        drop(tx);
        worker.await.unwrap().unwrap();
        let (tx, worker) = runtime::spawn_persistent(&path, 4, 1).await.unwrap();
        tx.evidence(root, "sensor".into(), 0.5).await.unwrap();
        reference.knowledge_mut().evidence(root, "sensor", 0.5);
        reference.knowledge_mut().revise(usize::MAX);
        for step in 0..24 {
            let x = if step % 2 == 0 {
                [1., 0., 0., 0.]
            } else {
                [0., -0.8, 1., 1.]
            };
            let y = step as f32 / 16. - 0.8;
            let a = tx.observe("probe".into(), x.to_vec(), y).await.unwrap();
            let b = reference.experience("probe", &x, y);
            for (p, q) in [
                (a.prediction, b.prediction),
                (a.error, b.error),
                (a.reflection, b.reflection),
                (a.estimated_error, b.estimated_error),
                (a.context_weight, b.context_weight),
            ] {
                assert_eq!(p.to_bits(), q.to_bits());
            }
            assert_eq!(
                (a.episode_id, a.recalled, a.hypotheses),
                (b.episode_id, b.recalled, b.hypotheses)
            );
        }
        drop(tx);
        worker.await.unwrap().unwrap();
        let restored = storage::load(&path).unwrap();
        assert_eq!(restored.memory().episodes(), reference.memory().episodes());
        assert_eq!(
            restored.knowledge().beliefs(),
            reference.knowledge().beliefs()
        );
    });
}

#[test]
fn cli_survives_process_boundaries_and_never_resets_on_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.sqlite3");
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_genesis"))
            .arg("--state")
            .arg(&path)
            .args(args)
            .output()
            .unwrap()
    };
    assert!(!cli(&["inspect"]).status.success());
    assert!(!path.exists());
    for i in 1..=2 {
        let out = cli(&["observe", "солнце", "0.5", "1", "0"]);
        assert!(out.status.success(), "{:?}", out);
        assert_eq!(storage::load(&path).unwrap().memory().episodes().len(), i);
    }
    let before = std::fs::read(&path).unwrap();
    assert!(cli(&["predict", "1", "0"]).status.success());
    assert!(!cli(&["observe", "bad", "0", "0"]).status.success());
    assert!(cli(&["inspect"]).status.success());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn abrupt_exit_after_acknowledgement_keeps_the_last_event() {
    // Re-enter this test in a child that skips runtime shutdown and all Drop handlers.
    const CHILD: &str = "GENESIS_TEST_CRASH_DIR";
    if let Some(dir) = std::env::var_os(CHILD) {
        run(async {
            let path = std::path::PathBuf::from(dir).join("crash.sqlite3");
            let (tx, _worker) = runtime::spawn_persistent(&path, 2, 1).await.unwrap();
            tx.observe("saved".into(), vec![1., 1.], 0.9).await.unwrap();
            std::process::exit(42);
        });
    }
    let dir = tempfile::tempdir().unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "abrupt_exit_after_acknowledgement_keeps_the_last_event",
        ])
        .env(CHILD, dir.path())
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(42), "{child:?}");
    let mut saved = storage::load(dir.path().join("crash.sqlite3")).unwrap();
    let mut control = Brain::new(2);
    control.experience("saved", &[1., 1.], 0.9);
    assert_eq!(saved.memory().episodes(), control.memory().episodes());
    assert_eq!(saved.predict(&[1., 1.]), control.predict(&[1., 1.]));
}

#[test]
fn failed_belief_write_rolls_back_model_and_episode_changes() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rollback.db");
        let (tx, worker) = runtime::spawn_persistent(&path, 2, 1).await.unwrap();
        tx.observe("first".into(), vec![1., 1.], 0.5).await.unwrap();
        let mut before = storage::load(&path).unwrap();
        let db = Connection::open(&path).unwrap();
        // The header, recalled slot and new episode were written earlier in this transaction.
        db.execute_batch(
            "CREATE TRIGGER stop_write BEFORE INSERT ON records WHEN NEW.kind=2
                          BEGIN SELECT RAISE(ABORT,'forced belief write error'); END;",
        )
        .unwrap();
        assert!(matches!(
            tx.observe("second".into(), vec![1., 1.], -0.5).await,
            Err(SubmitError::Storage(_))
        ));
        assert!(matches!(
            worker.await.unwrap(),
            Err(storage::Error::Sqlite(_))
        ));
        assert_eq!(tx.flush().await, Err(SubmitError::Closed));
        let mut after = storage::load(&path).unwrap();
        assert_eq!(before.memory().episodes(), after.memory().episodes());
        assert_eq!(before.memory().tick(), after.memory().tick());
        assert_eq!(before.knowledge().beliefs(), after.knowledge().beliefs());
        assert_eq!(before.predict(&[1., 1.]), after.predict(&[1., 1.]));
    });
}

#[test]
fn invalid_requests_and_stale_writers_cannot_overwrite_committed_state() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.db");
        let (a, first) = runtime::spawn_persistent(&path, 1, 1).await.unwrap();
        let (b, second) = runtime::spawn_persistent(&path, 1, 1).await.unwrap();
        let result = a.observe("invalid".into(), vec![f32::NAN], 0.).await;
        assert!(matches!(
            result,
            Err(SubmitError::Invalid(InputError::NonFinite))
        ));
        b.observe("accepted".into(), vec![1.], 0.25).await.unwrap();
        assert!(matches!(
            a.observe("stale".into(), vec![1.], 0.5).await,
            Err(SubmitError::Storage(_))
        ));
        assert!(matches!(
            first.await.unwrap(),
            Err(storage::Error::Conflict)
        ));
        drop(b);
        let expected = second.await.unwrap().unwrap();
        assert_eq!(
            storage::load(&path).unwrap().memory().episodes(),
            expected.memory().episodes()
        );
    });
}

#[test]
fn refuses_unknown_versions_corruption_and_unrelated_files() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("format.db");
        let (tx, worker) = runtime::spawn_persistent(&path, 2, 1).await.unwrap();
        tx.observe("sample".into(), vec![1., 0.], 0.5)
            .await
            .unwrap();
        drop(tx);
        worker.await.unwrap().unwrap();
        let db = Connection::open(&path).unwrap();
        db.execute_batch("PRAGMA user_version=999").unwrap();
        assert!(matches!(
            runtime::spawn_persistent(&path, 2, 1).await,
            Err(storage::Error::Version(999))
        ));
        assert!(matches!(
            storage::load(&path),
            Err(storage::Error::Version(999))
        ));
        db.execute_batch(
            "PRAGMA user_version=1; UPDATE records SET data=X'00' WHERE kind=1 AND slot=0",
        )
        .unwrap();
        let damaged = std::fs::read(&path).unwrap();
        assert!(matches!(
            storage::load(&path),
            Err(storage::Error::Invalid(_))
        ));
        assert!(runtime::spawn_persistent(&path, 2, 1).await.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), damaged);
        let other = dir.path().join("other.db");
        Connection::open(&other)
            .unwrap()
            .execute_batch("CREATE TABLE unrelated(x)")
            .unwrap();
        let before = std::fs::read(&other).unwrap();
        assert!(matches!(
            runtime::spawn_persistent(&other, 2, 1).await,
            Err(storage::Error::Foreign)
        ));
        assert_eq!(std::fs::read(&other).unwrap(), before);
    });
}

#[test]
fn new_disjoint_observation_leaves_old_rows_untouched() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("incremental.db");
        let (tx, worker) = runtime::spawn_persistent(&path, 2, 2).await.unwrap();
        tx.observe("a".into(), vec![1., 0.], 1.).await.unwrap();
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "CREATE TRIGGER no_rewrite BEFORE UPDATE ON records
                          BEGIN SELECT RAISE(ABORT,'old row rewritten'); END;",
        )
        .unwrap();
        tx.observe("b".into(), vec![0., 1.], -1.).await.unwrap();
        drop(tx);
        worker.await.unwrap().unwrap();
        assert_eq!(storage::load(path).unwrap().memory().episodes().len(), 2);
    });
}

#[test]
fn rejects_sqlite_temporary_names_before_accepting_events() {
    run(async {
        for name in ["", ":memory:"] {
            assert!(matches!(
                runtime::spawn_persistent(name, 2, 1).await,
                Err(storage::Error::Invalid(_))
            ));
        }
    });
}

#[test]
fn long_cyclic_dependencies_survive_reopening_without_self_confirmation() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.sqlite3");
        let (tx, worker) = runtime::spawn_persistent(&path, 1, 2).await.unwrap();
        let root = tx
            .observe("first".into(), vec![1.], 0.6)
            .await
            .unwrap()
            .belief_id;
        let mut last = root;
        for i in 0..20 {
            last = tx.derive(format!("step-{i}"), vec![last]).await.unwrap();
        }
        assert_eq!(root, tx.derive("first".into(), vec![last]).await.unwrap());
        tx.evidence(root, "station".into(), 1.).await.unwrap();
        let saved = storage::load(&path).unwrap();
        let beliefs = saved.knowledge().beliefs();
        assert_eq!(
            beliefs[root].origins,
            [
                Origin::Observation("input".into()),
                Origin::Derived(vec![last])
            ]
        );
        assert!(beliefs
            .iter()
            .all(|b| (b.confidence - 0.7310586).abs() < 1e-6));
        drop(tx);
        worker.await.unwrap().unwrap();
        let (tx, worker) = runtime::spawn_persistent(&path, 1, 2).await.unwrap();
        tx.evidence(root, "station".into(), -1.).await.unwrap();
        drop(tx);
        worker.await.unwrap().unwrap();
        let revised = storage::load(&path).unwrap();
        assert!(revised
            .knowledge()
            .beliefs()
            .iter()
            .all(|b| b.history.len() == 3 && (b.confidence - 0.26894143).abs() < 1e-6));
    });
}

#[test]
fn first_read_after_interrupted_disk_write_recovers_the_last_commit() {
    const CHILD: &str = "GENESIS_TEST_INTERRUPTED_DIR";
    if let Some(dir) = std::env::var_os(CHILD) {
        let path = std::path::PathBuf::from(dir).join("interrupted.db");
        assert!(!path.exists());
        run(async {
            let (tx, worker) = runtime::spawn_persistent(&path, 1, 1).await.unwrap();
            tx.observe("committed".into(), vec![1.], 0.8).await.unwrap();
            drop(tx);
            worker.await.unwrap().unwrap();
        });
        // Spill an uncommitted page to disk and exit before SQLite can roll back.
        let mut db = Connection::open(path).unwrap();
        let write = db.transaction().unwrap();
        write
            .execute("UPDATE checkpoint SET data=X'FF'", [])
            .unwrap();
        write.cache_flush().unwrap();
        std::process::exit(42);
    }
    let dir = tempfile::tempdir().unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "first_read_after_interrupted_disk_write_recovers_the_last_commit",
        ])
        .env(CHILD, dir.path())
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(42), "{child:?}");
    let path = dir.path().join("interrupted.db");
    assert!(dir.path().join("interrupted.db-journal").exists());
    let mut saved = storage::load(&path).unwrap();
    let mut control = Brain::new(1);
    control.experience("committed", &[1.], 0.8);
    assert_eq!(saved.memory().episodes(), control.memory().episodes());
    assert_eq!(saved.predict(&[1.]), control.predict(&[1.]));
}
