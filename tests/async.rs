use genesis::{
    runtime::{spawn, SubmitError},
    Brain, InputError,
};

#[test]
fn revision_crosses_batches_even_after_senders_disconnect() {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let (tx, worker) = spawn(Brain::new(2), 1);
            let first = tx.observe("A".into(), vec![1., 1.], 0.3).await.unwrap();
            let root = first.hypotheses[0];
            let mut last = root;
            for i in 0..50 {
                last = tx.derive(format!("child-{i}"), vec![last]).await.unwrap();
            }
            tx.evidence(root, "sample".into(), 1.).await.unwrap();
            tx.flush().await.unwrap();
            tx.evidence(root, "sample".into(), -1.).await.unwrap();
            drop(tx);
            let brain = worker.await.unwrap();
            assert_eq!(brain.knowledge().pending(), 0);
            let b = &brain.knowledge().beliefs()[last];
            assert_eq!(b.history.len(), 3);
            assert!(b.history[1] > 0.5 && b.confidence < 0.5);
        });
}

#[test]
fn one_slot_multiple_producers_and_invalid_requests() {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let (tx, worker) = spawn(Brain::new(2), 1);
            let id = tx
                .observe("A".into(), vec![1., 1.], 0.5)
                .await
                .unwrap()
                .belief_id;
            assert_eq!(
                tx.derive("bad".into(), vec![999]).await,
                Err(SubmitError::UnknownBelief)
            );
            assert_eq!(
                tx.evidence(id, "s".into(), f32::NAN).await,
                Err(SubmitError::InvalidEvidence)
            );
            assert!(matches!(
                tx.observe("bad".into(), vec![0.], 0.).await,
                Err(SubmitError::Invalid(InputError::Dimension))
            ));
            let mut handles = Vec::new();
            for n in 0..20 {
                let tx = tx.clone();
                handles.push(tokio::spawn(async move {
                    tx.observe(n.to_string(), vec![1., 0.], 0.5)
                        .await
                        .unwrap()
                        .episode_id
                }));
            }
            drop(tx);
            let mut seen = std::collections::BTreeSet::new();
            for h in handles {
                assert!(seen.insert(h.await.unwrap()));
            }
            let brain = worker.await.unwrap();
            assert_eq!(brain.memory().episodes().len(), 21);
            assert_eq!(brain.knowledge().pending(), 0);
        });
}
