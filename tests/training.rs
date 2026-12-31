use genesis::{
    priorities::MAX_PRIORITIES,
    storage::{self, training::*},
    Brain,
};
use std::{fs, path::Path};

#[test]
fn paired_histories_outlive_the_window_then_reverse() {
    let dir = tempfile::tempdir().unwrap();
    let topics = ["a", "b"];
    for expected in [0, 1] {
        let path = dir.path().join(format!("{expected}.sqlite"));
        let file = dir.path().join("input");
        let mut data = String::new();
        for learned in [expected, 1 - expected] {
            for i in 0..40 {
                for (j, key) in topics.iter().enumerate() {
                    let target = if j == learned || i % 2 == 0 {
                        0.9
                    } else {
                        -0.9
                    };
                    let features = if j == 0 { "1 0 0" } else { "0 1 0" };
                    data += &format!("{key} {target} {features}\n");
                }
            }
            data += &"filler 0 0 0 1\n".repeat(80);
            fs::write(&file, &data).unwrap();
            let report = train(&path, &file, MAX_BATCH).unwrap();
            assert_eq!(report.online.count, 160);
            let full = storage::load(&path).unwrap();
            let active = storage::load_active(&path).unwrap();
            assert!(active
                .memory()
                .episodes()
                .iter()
                .all(|e| e.event == "filler"));
            let c = active.choose(&topics).unwrap();
            let old = active.choose_window(&topics).unwrap();
            println!(
                "initial={expected} stable={learned} window={} persistent={} a={:.4} b={:.4}",
                old.position,
                c.position,
                active.priority("a").unwrap().skill,
                active.priority("b").unwrap().skill
            );
            assert_eq!(old.position, 0);
            assert_eq!(c.position, learned);
            assert_eq!(c, full.choose(&topics).unwrap());
            assert_eq!(active.choose(&["b", "a"]).unwrap().topic, c.topic);
            assert_eq!(
                active.priorities().collect::<Vec<_>>(),
                full.priorities().collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn prerecord_prediction_is_used_and_capacity_does_not_remove_evidence() {
    let mut b = Brain::new(1);
    let r = b.experience("first", &[1.], 0.8);
    assert_eq!(b.priority("first").unwrap().skill, 0.);
    assert_eq!(r.prediction, 0.);
    let r = b.experience("first", &[1.], 0.8);
    let expected = (0.8_f32.powi(2) - r.error.powi(2)) / 8.;
    assert!((b.priority("first").unwrap().skill - expected).abs() < 1e-6);
    for n in 0..MAX_PRIORITIES {
        b.experience(&format!("t{n}"), &[1.], -1.);
    }
    assert_eq!(b.priorities().count(), MAX_PRIORITIES);
    assert!(b.priority("first").is_none());
    assert_eq!(b.memory().total(), MAX_PRIORITIES + 2);
    assert!(b.knowledge().find("first").is_some());
    assert!(b
        .priorities()
        .all(|(_, p)| (0.5..=1.5).contains(&p.multiplier())));
}

#[test]
fn resumed_training_matches_one_pass_and_frozen_check_is_read_only() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("part.sqlite");
    let other = d.path().join("whole.sqlite");
    let source = Path::new("datasets/train.txt");
    let check = Path::new("datasets/check.txt");
    assert_eq!(train(&path, source, 75).unwrap().online.count, 75);
    let rest = train(&path, source, MAX_BATCH).unwrap();
    assert_eq!((rest.skipped, rest.total, rest.online.count), (75, 144, 69));
    train(&other, source, MAX_BATCH).unwrap();
    let before = fs::read(&path).unwrap();
    let empty = train(&path, source, MAX_BATCH).unwrap();
    assert_eq!(empty.online.mae(), None);
    let measured = evaluate(&path, check).unwrap();
    assert_eq!(measured, evaluate(&other, check).unwrap());
    assert_eq!(measured.0.count, 16);
    assert_eq!(
        storage::load(&path).unwrap().memory().episodes(),
        storage::load(&other).unwrap().memory().episodes()
    );
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn validation_precedes_writes_and_changed_prefix_is_rejected() {
    let d = tempfile::tempdir().unwrap();
    let db = d.path().join("model");
    let src = d.path().join("source");
    for invalid in [
        "",
        "a 1 1\nb 0 1 1",
        "a NaN 1",
        "a -1 inf",
        "a 1",
        "a 0 1\nb 0 2",
    ] {
        fs::write(&src, invalid).unwrap();
        assert!(train(&db, &src, 1).is_err());
        assert!(!db.exists());
    }
    fs::write(&src, "x 1 1\n".repeat(MAX_ROWS + 1)).unwrap();
    assert!(matches!(train(&db, &src, 1), Err(Error::Size)));
    fs::write(&src, "\u{feff}# notes\r\nданные 1 1\r\n").unwrap();
    for limit in [0, MAX_BATCH + 1] {
        assert!(matches!(train(&db, &src, limit), Err(Error::Limit)));
    }
    train(&db, &src, 1).unwrap();
    let before = fs::read(&db).unwrap();
    for mismatch in ["данные 0 1", "данные 1 0", "другое 1 1"] {
        fs::write(&src, format!("{mismatch}\nновое 0 1")).unwrap();
        assert!(matches!(train(&db, &src, 2), Err(Error::Mismatch(1))));
    }
    assert_eq!(fs::read(&db).unwrap(), before);
}

#[test]
fn failed_snapshot_rolls_back_row_and_bad_checksum_is_rejected() {
    let d = tempfile::tempdir().unwrap();
    let db = d.path().join("model");
    let src = Path::new("datasets/train.txt");
    train(&db, src, 1).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "CREATE TRIGGER stop BEFORE UPDATE ON priorities_v1 BEGIN SELECT RAISE(ABORT,'stop'); END;",
    )
    .unwrap();
    assert!(train(&db, src, 2).is_err());
    let b = storage::load(&db).unwrap();
    assert_eq!(b.memory().total(), 1);
    assert_eq!(b.priority("signal").unwrap().observations, 1);
    conn.execute_batch("DROP TRIGGER stop; UPDATE priorities_v1 SET crc=crc+1;")
        .unwrap();
    assert!(storage::load(&db).is_err());
    assert!(storage::load_active(&db).is_err());
}
