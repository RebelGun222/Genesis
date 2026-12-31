use genesis::{
    core_net::{fit, load, Corpus, Error, Model},
    storage,
};
use rusqlite::Connection;
use std::fs;

fn sample() -> Corpus {
    let mut c = Corpus::default();
    for (x, y) in [
        ("день", "свет"),
        ("день", "утро"),
        ("ночь", "луна"),
        ("луна", "свет"),
    ] {
        c.push(&[x], y).unwrap();
    }
    c
}
#[test]
fn resumed_adam_and_vocabulary_growth_are_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("новая сеть.db");
    let c = sample();
    let mut expected = Model::new(&c, 42).unwrap();
    expected.train(&c, 13).unwrap();
    fit(&path, &c, 7, Some(42)).unwrap();
    fit(&path, &c, 6, None).unwrap();
    let bytes = |m: &Model| postcard::to_allocvec(m).unwrap();
    assert_eq!(bytes(&load(&path).unwrap()), bytes(&expected));
    let mut extra = Corpus::default();
    extra.push(&["новый", "день"], "туман").unwrap();
    expected.train(&extra, 4).unwrap();
    fit(&path, &extra, 4, None).unwrap();
    assert_eq!(bytes(&load(&path).unwrap()), bytes(&expected));
}
#[test]
fn evaluation_cannot_train_and_bad_updates_are_atomic() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("core.db");
    let c = sample();
    fit(&p, &c, 1, None).unwrap();
    let before = fs::read(&p).unwrap();
    let m = load(&p).unwrap();
    let saved = postcard::to_allocvec(&m).unwrap();
    for uniform in [true, false] {
        let (s, h) = m.evaluate(&c, uniform).unwrap();
        assert_eq!(s.count, 4);
        assert_eq!(h.len(), 4);
        assert!(s.mean_loss.is_finite());
    }
    let mut extra = Corpus::default();
    extra.push(&["день"], "другой").unwrap();
    assert!(matches!(m.evaluate(&extra, false), Err(Error::Unknown(_))));
    assert_eq!(saved, postcard::to_allocvec(&m).unwrap());
    assert!(matches!(fit(&p, &c, 1, Some(3)), Err(Error::Resume)));
    for n in [0, 4097] {
        assert!(matches!(fit(&p, &c, n, None), Err(Error::Budget)));
    }
    for i in 0..254 {
        extra.push(&[&i.to_string()], "день").unwrap();
    }
    assert!(matches!(fit(&p, &extra, 1, None), Err(Error::Corpus)));
    assert_eq!(before, fs::read(&p).unwrap());
}
#[test]
fn refuse_legacy_memory_foreign_schema_and_broken_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("brain.db");
    let c = sample();
    let db = Connection::open(&p).unwrap();
    db.execute_batch("CREATE TABLE unrelated(a INTEGER)")
        .unwrap();
    drop(db);
    let unchanged = |p: &std::path::Path| {
        let before = fs::read(p).unwrap();
        assert!(load(p).is_err());
        assert!(fit(p, &c, 1, None).is_err());
        assert_eq!(before, fs::read(p).unwrap());
    };
    unchanged(&p);
    let other = dir.path().join("old.db");
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_genesis"))
        .arg("--state")
        .arg(&other)
        .args(["train", "datasets/train.txt", "1"])
        .status()
        .unwrap();
    assert!(status.success());
    unchanged(&other);
    storage::load_active(&other).unwrap();
    let p = dir.path().join("model.db");
    fit(&p, &c, 2, None).unwrap();
    Connection::open(&p)
        .unwrap()
        .execute_batch("PRAGMA user_version=9")
        .unwrap();
    unchanged(&p);
    Connection::open(&p)
        .unwrap()
        .execute_batch("PRAGMA user_version=1;UPDATE learner SET payload=x'11'")
        .unwrap();
    unchanged(&p);
}
#[test]
fn plain_utf8_prefixes_match_explicit_training_examples() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("пример.txt");
    fs::write(&file, "\u{feff}раз два три\r\nчетыре пять\n").unwrap();
    let plain = Corpus::read(&file, true).unwrap();
    fs::write(&file, "раз\tдва\nраз два\tтри\nчетыре\tпять\n").unwrap();
    let explicit = Corpus::read(&file, false).unwrap();
    let train = |c: &Corpus| {
        let mut m = Model::new(c, 12).unwrap();
        m.train(c, 8).unwrap();
        postcard::to_allocvec(&m).unwrap()
    };
    assert_eq!(train(&plain), train(&explicit));
    let mut c = Corpus::default();
    assert!(c.push(&["x"; 33], "y").is_err());
    assert!(c.push(&["x"], "two words").is_err());
    assert!(c.push(&[], "x").is_err());
    assert!(c.push(&["x"], &"а".repeat(49)).is_err());
}
