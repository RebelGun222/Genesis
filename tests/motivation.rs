use genesis::{
    motivation::{ChoiceError, Drive, MAX_TOPICS},
    runtime, storage, Brain,
};
use std::collections::BTreeSet;

fn run(f: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(f);
}

#[test]
fn explores_all_topics_then_changes_learned_gates() {
    let mut b = Brain::new(4);
    let topics = ["a", "b", "c", "d"];
    let mut visited = BTreeSet::new();
    for _ in 0..4 {
        let c = b.choose(&topics).unwrap();
        assert_eq!(c.drive, Drive::Curiosity);
        assert!(visited.insert(c.position));
        let x = std::array::from_fn::<_, 4, _>(|i| f32::from(i == c.position));
        b.experience(&c.topic, &x, 0.8);
    }
    for _ in 0..20 {
        let c = b.choose(&topics).unwrap();
        let x = std::array::from_fn::<_, 4, _>(|i| f32::from(i == c.position));
        b.experience(&c.topic, &x, 0.8);
    }
    let choice = b.choose(&topics).unwrap();
    assert!(choice.gates.iter().any(|g| (*g - 0.5).abs() > 0.01));
    assert_ne!(choice.gates, b.choose_fixed(&topics).unwrap().gates);
    assert_eq!(b.choose(&[]), Err(ChoiceError::Size));
    assert_eq!(b.choose(&["x"; MAX_TOPICS + 1]), Err(ChoiceError::Size));
    assert_eq!(b.choose(&[" "]), Err(ChoiceError::Empty));
}

#[test]
fn neglected_topics_get_serviced_and_conflicting_sources_remain_distinct() {
    let mut b = Brain::new(2);
    b.experience("forgotten", &[0., 1.], 0.);
    for _ in 0..40 {
        b.experience("familiar", &[1., 0.], 0.);
    }
    assert_eq!(
        b.choose(&["familiar", "forgotten"]).unwrap().topic,
        "forgotten"
    );
    assert!(b.choose(&["familiar", "forgotten"]).unwrap().overdue);
    let id = b.knowledge().find("familiar").unwrap();
    b.knowledge_mut().evidence(id, "positive", 1.);
    b.knowledge_mut().evidence(id, "negative", -1.);
    b.knowledge_mut().revise(16);
    assert_eq!(b.choose(&["familiar"]).unwrap().drive, Drive::Contradiction);
    assert_eq!(b.knowledge().beliefs()[id].confidence, 0.5);
}

#[test]
fn restart_preserves_choice_and_audit_is_not_evidence() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("motivation.sqlite3");
        let (tx, worker) = runtime::spawn_persistent(&path, 2, 2).await.unwrap();
        for i in 0..90 {
            let (name, x, y) = if i % 3 == 0 {
                ("a", [1., 0.], 0.8)
            } else if i % 3 == 1 {
                ("b", [1., 0.], -0.8)
            } else {
                ("c", [0., 1.], 0.3)
            };
            tx.observe(name.into(), x.to_vec(), y).await.unwrap();
        }
        let topics = vec!["a".into(), "b".into(), "c".into()];
        let original = tx.choose(topics.clone()).await.unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(original, tx.choose(topics.clone()).await.unwrap());
        assert_eq!(bytes, std::fs::read(&path).unwrap());
        drop(tx);
        worker.await.unwrap().unwrap();
        let (tx, worker) = runtime::spawn_persistent(&path, 2, 1).await.unwrap();
        assert_eq!(original, tx.choose(topics.clone()).await.unwrap());
        let mut before = storage::load(&path).unwrap();
        assert_eq!(original, before.choose(&["a", "b", "c"]).unwrap());
        tx.consolidate().await.unwrap();
        let audit = storage::last_audit(&path).unwrap().unwrap();
        assert!(audit.choice.gates.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(original, tx.choose(topics).await.unwrap());
        drop(tx);
        worker.await.unwrap().unwrap();
        let mut after = storage::load(&path).unwrap();
        assert_eq!(before.memory().episodes(), after.memory().episodes());
        assert_eq!(before.knowledge().beliefs(), after.knowledge().beliefs());
        assert_eq!(before.predict(&[1., 0.]), after.predict(&[1., 0.]));
        assert_eq!(storage::last_audit(&path).unwrap(), Some(audit));
    });
}

#[test]
fn audit_records_actual_disagreement_and_rolls_back_with_review() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("audit.sqlite3");
        let (tx, worker) = runtime::spawn_persistent(&path, 1, 1).await.unwrap();
        let a = tx.observe("a".into(), vec![1.], 1.).await.unwrap();
        let b = tx.observe("b".into(), vec![1.], -1.).await.unwrap();
        tx.consolidate().await.unwrap();
        let audit = storage::last_audit(&path).unwrap().unwrap();
        assert_eq!(audit.episode, a.episode_id);
        assert_eq!(audit.counterexample, Some(b.episode_id));
        assert_eq!(audit.gap, 2.);
        tx.observe("c".into(), vec![1.], 0.).await.unwrap();
        rusqlite::Connection::open(&path).unwrap().execute_batch(
            "CREATE TRIGGER stop_focus BEFORE INSERT ON focus_v1 BEGIN SELECT RAISE(ABORT,'forced'); END;"
        ).unwrap();
        assert!(tx.consolidate().await.is_err());
        assert!(worker.await.unwrap().is_err());
        assert_eq!(storage::reviews(&path).unwrap().0, 2);
        assert_eq!(storage::last_audit(&path).unwrap(), Some(audit));
    });
}
