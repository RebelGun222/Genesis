use genesis::{runtime, storage, world::*, Brain};

fn step(state: u8, action: u8, next: u8, reward: f32, terminal: bool) -> Transition {
    Transition {
        state,
        action,
        next,
        reward,
        terminal,
    }
}

fn budget(depth: u8) -> Budget {
    Budget {
        depth,
        ..Default::default()
    }
}

#[test]
fn delays_and_targets_are_distinct_and_rollouts_leave_no_evidence() {
    let mut b = Brain::new(DIM);
    for t in [
        step(0, 0, 1, 0.3, true),
        step(0, 1, 2, -0.1, false),
        step(2, 0, 3, 1., true),
        step(1, 0, 3, 1., true),
    ] {
        b.learn_transition(t).unwrap();
    }
    let before = b.memory().episodes().to_vec();
    let beliefs = b.knowledge().beliefs().to_vec();
    let w = b.world();
    assert_eq!(w.plan(0, Goal::Return, budget(1)).unwrap().action, Some(0));
    let p = w.plan(0, Goal::Return, budget(4)).unwrap();
    assert_eq!(p.action, Some(1));
    assert!((p.value - 0.85).abs() < 1e-6);
    assert_eq!(
        w.plan(0, Goal::Reach(1), budget(4)).unwrap().action,
        Some(0)
    );
    assert_eq!(
        w.plan(0, Goal::Reach(3), budget(4)).unwrap().alternatives[0].score,
        0.
    );
    assert_eq!(
        w.plan(0, Goal::Reach(3), budget(1)),
        Err(WorldError::Unreachable)
    );
    assert_eq!(w.plan(3, Goal::Reach(3), budget(1)).unwrap().action, None);
    assert_eq!(w.plan(3, Goal::Return, budget(1)), Err(WorldError::Unknown));
    assert_eq!(b.memory().episodes(), before);
    assert_eq!(b.knowledge().beliefs(), beliefs);
}

#[test]
fn estimates_are_prequential_and_account_for_risk() {
    let mut b = Brain::new(DIM);
    let first = b.learn_transition(step(0, 0, 1, 1., true)).unwrap();
    assert_eq!(first.predicted_reward, None);
    let second = b.learn_transition(step(0, 0, 2, 0., true)).unwrap();
    assert_eq!(second.predicted_reward, Some(1.));
    assert_eq!(second.outcome_probability, Some(0.));
    for _ in 0..2 {
        b.learn_transition(step(0, 0, 2, 0., true)).unwrap();
    }
    b.learn_transition(step(0, 1, 2, 0.3, true)).unwrap();
    assert_eq!(
        b.world().plan(0, Goal::Return, budget(4)).unwrap().action,
        Some(1)
    );
    assert_eq!(
        b.world().plan(0, Goal::Reach(1), budget(4)).unwrap().value,
        0.25
    );
    for _ in 0..HISTORY {
        b.learn_transition(step(0, 0, 1, 1., true)).unwrap();
    }
    let p = b.world().plan(0, Goal::Return, budget(4)).unwrap();
    assert_eq!((p.value, p.alternatives[0].samples), (1., HISTORY));
}

#[test]
fn cycles_are_memoized_and_exhaustion_never_selects_a_partial_winner() {
    let mut b = Brain::new(DIM);
    for a in 0..ACTIONS {
        b.learn_transition(step(0, a, 0, -0.25, false)).unwrap();
    }
    let p = b
        .world()
        .plan(0, Goal::Return, Budget { depth: 8, work: 64 })
        .unwrap();
    assert_eq!((p.action, p.evaluations), (Some(0), 64));
    assert!((p.value + 0.25 * (1. - 0.95f64.powi(8)) / 0.05).abs() < 1e-10);
    assert_eq!(
        b.decide(0, &[], Budget { depth: 8, work: 63 }),
        Err(WorldError::Exhausted(63))
    );
}

#[test]
fn rejects_bad_inputs_and_only_explores_available_actions() {
    let mut b = Brain::new(DIM);
    for t in [
        step(128, 0, 0, 0., true),
        step(0, 0, 128, 0., true),
        step(0, 8, 0, 0., true),
        step(1, 0, 1, f32::NAN, false),
        step(1, 0, 0, -1.1, false),
    ] {
        assert!(b.learn_transition(t).is_err());
    }
    for q in [
        budget(0),
        budget(9),
        Budget { depth: 1, work: 0 },
        Budget {
            depth: 2,
            work: MAX_WORK + 1,
        },
    ] {
        assert_eq!(b.decide(0, &[0], q), Err(WorldError::Budget));
    }
    assert_eq!(b.memory().total(), 0);
    assert_eq!(b.decide(0, &[0, 0], budget(1)), Err(WorldError::Actions));
    assert_eq!(b.decide(0, &[4], budget(1)).unwrap().action, 4);
    b.learn_transition(step(0, 4, 0, 1., false)).unwrap();
    assert_eq!(b.decide(0, &[4, 5], budget(1)).unwrap().action, 5);
    assert_eq!(b.decide(0, &[], budget(1)).unwrap().action, 4);
    let mut old = Brain::new(1);
    assert!(old.learn_transition(step(1, 0, 1, 1., true)).is_err());
    assert_eq!(old.memory().total(), 0);
}

// Exhaust all 2^8 deterministic maps for two states, two actions,
// rewards +/-1 and both possible successors. Independent open-loop enumeration.
#[test]
fn compare_all_256_small_maps_to_exhaustive_sequences() {
    for bits in 0..256usize {
        let mut b = Brain::new(DIM);
        let edge = |i: usize| {
            (
                (bits >> (2 * i)) & 1,
                if bits & (2 << (2 * i)) == 0 { -1. } else { 1. },
            )
        };
        for i in 0..4 {
            let (n, r) = edge(i);
            b.learn_transition(step((i / 2) as u8, (i % 2) as u8, n as u8, r as f32, false))
                .unwrap();
        }
        for start in 0..2 {
            let mut reference = [f64::NEG_INFINITY; 2];
            for seq in 0..16 {
                let mut state = start;
                let mut sum = 0.;
                for j in 0..4 {
                    let (n, r) = edge(2 * state + ((seq >> j) & 1));
                    sum += r * 0.95f64.powi(j);
                    state = n;
                }
                reference[seq & 1] = reference[seq & 1].max(sum);
            }
            let p = b
                .world()
                .plan(start as u8, Goal::Return, budget(4))
                .unwrap();
            assert_eq!(p.alternatives.len(), 2);
            for a in p.alternatives {
                assert!((a.score - reference[a.action as usize]).abs() < 1e-9)
            }
        }
    }
}

fn run(f: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(f);
}

#[test]
fn durable_window_mixed_with_legacy_events_and_archive_integrity() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mind.sqlite");
        let (tx, worker) = runtime::spawn_persistent(&path, DIM, 2).await.unwrap();
        tx.observe("world/0/1".into(), vec![0.; DIM], 1.)
            .await
            .unwrap();
        assert_eq!(
            tx.plan(0, Goal::Return, budget(1)).await,
            Err(runtime::SubmitError::World(WorldError::Unknown))
        );
        tx.step(step(127, 7, 0, 0., false)).await.unwrap();
        for i in 0..72 {
            tx.step(step(0, 0, 1, if i < 40 { -1. } else { 1. }, true))
                .await
                .unwrap();
        }
        let bytes = std::fs::read(&path).unwrap();
        let d = tx.decide(127, vec![], budget(2)).await.unwrap();
        let active = tx.decide(0, vec![], budget(2)).await.unwrap();
        assert_eq!(active.specialists.len(), 1);
        assert_eq!(d.forecast.as_ref().unwrap().value, 0.95);
        assert_eq!(bytes, std::fs::read(&path).unwrap());
        drop(tx);
        worker.await.unwrap().unwrap();
        for b in [
            storage::load(&path).unwrap(),
            storage::load_active(&path).unwrap(),
        ] {
            assert_eq!(b.memory().total(), 74);
            assert_eq!(b.world().last(), Some(step(0, 0, 1, 1., true)));
            assert_eq!(b.decide(127, &[], budget(2)).unwrap(), d);
            assert_eq!(b.decide(0, &[], budget(2)).unwrap(), active);
        }
        let db = rusqlite::Connection::open(&path).unwrap();
        db.execute("UPDATE world_steps_v1 SET crc=crc+1 WHERE slot=2", [])
            .unwrap();
        assert!(storage::load_active(&path).is_ok());
        assert!(storage::load(&path).is_err());
        db.execute("UPDATE world_steps_v1 SET crc=crc+1 WHERE slot=73", [])
            .unwrap();
        assert!(storage::load_active(&path).is_err());
    });
}

#[test]
fn failed_write_rolls_back_both_episode_and_world() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mind.sqlite");
        let (tx, worker) = runtime::spawn_persistent(&path, DIM, 1).await.unwrap();
        let t = step(0, 0, 0, 0.5, false);
        tx.step(t).await.unwrap();
        rusqlite::Connection::open(&path).unwrap().execute_batch("CREATE TRIGGER stop_world BEFORE INSERT ON world_steps_v1 BEGIN SELECT RAISE(ABORT,'forced'); END;").unwrap();
        assert!(tx.step(step(1, 1, 0, 1., true)).await.is_err());
        assert!(worker.await.unwrap().is_err());
        let b = storage::load(&path).unwrap();
        assert_eq!(b.memory().total(), 1);
        assert_eq!(b.world().last(), Some(t));
        assert_eq!(
            b.world().plan(1, Goal::Return, budget(2)),
            Err(WorldError::Unknown)
        );
    });
}

#[test]
fn life_preserves_state_and_respects_a_shared_budget() {
    use genesis::life::{live, Environment, Outcome, Stop};
    struct Loop;
    impl Environment for Loop {
        fn start(&self) -> u8 {
            0
        }
        fn available(&self, _: u8) -> u8 {
            1
        }
        fn outcome(&self, s: u8, _: u8) -> Outcome {
            Outcome {
                next: 1 - s,
                reward: 0.25,
                terminal: false,
            }
        }
    }
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.sqlite");
        assert!(live(&path, &Loop, 65, budget(1)).await.is_err());
        assert!(!path.exists());
        let r = live(&path, &Loop, 1, budget(1)).await.unwrap();
        assert_eq!(r.stop, Stop::Steps);
        let r = live(&path, &Loop, 10, Budget { depth: 1, work: 1 })
            .await
            .unwrap();
        assert_eq!(r.cycles[0].observation.state, 1);
        assert_eq!(r.stop, Stop::Work);
        assert_eq!(r.evaluations, 1);
        assert_eq!(storage::load(&path).unwrap().memory().total(), 3);
    });
}

#[test]
fn local_specialists_learn_and_retire_without_erasing_the_archive() {
    let mut b = Brain::new(DIM);
    for a in 0..=1 {
        b.learn_transition(step(0, a, 1, 0., true)).unwrap();
    }
    let first = b.decide(0, &[], budget(2)).unwrap();
    assert!(first.specialists.is_empty());
    for i in 0..8 {
        b.learn_transition(step(0, 0, 1, if i % 2 == 0 { 1. } else { -1. }, true))
            .unwrap();
    }
    let second = b.decide(0, &[], budget(2)).unwrap();
    assert_eq!(second.specialists.len(), 1);
    assert_ne!(second.specialists[0].weights, vec![0.1; 3]);
    assert_ne!(first.state, second.state);
    for _ in 0..64 {
        b.learn_transition(step(2, 0, 3, -1., true)).unwrap();
    }
    let last = b.decide(0, &[], budget(2)).unwrap();
    assert_eq!(last.forecast, second.forecast);
    assert!(last.specialists.is_empty());
    assert_eq!(b.memory().total(), 74);
}

#[test]
fn competing_writers_cannot_mix_histories() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("race.sqlite");
        let (a, wa) = runtime::spawn_persistent(&path, DIM, 1).await.unwrap();
        let (b, wb) = runtime::spawn_persistent(&path, DIM, 1).await.unwrap();
        let t = step(0, 0, 1, 0.5, false);
        a.step(t).await.unwrap();
        assert!(b.step(step(0, 1, 2, -1., true)).await.is_err());
        assert!(matches!(wb.await.unwrap(), Err(storage::Error::Conflict)));
        drop(a);
        wa.await.unwrap().unwrap();
        assert_eq!(storage::load_active(&path).unwrap().world().last(), Some(t));
    });
}

#[test]
fn cli_resume_matches_uninterrupted_decisions() {
    let dir = tempfile::tempdir().unwrap();
    let invoke = |name: &str, cmd: &[&str]| {
        let r = std::process::Command::new(env!("CARGO_BIN_EXE_genesis"))
            .arg("--state")
            .arg(dir.path().join(name))
            .args(cmd)
            .output()
            .unwrap();
        assert!(r.status.success(), "{:?}", r.stderr);
        r.stdout
    };
    invoke("whole", &["live", "16", "left"]);
    invoke("split", &["live", "7", "left"]);
    invoke("split", &["live", "9", "left"]);
    let probe = invoke("split", &["decide", "0"]);
    assert_eq!(probe, invoke("whole", &["decide", "0"]));
    assert!(String::from_utf8(probe).unwrap().contains("прогноз"));
    invoke("manual", &["step", "0", "1", "2", "0.5", "done"]);
    invoke("manual", &["plan", "0", "2", "2"]);
    invoke("manual", &["verify"]);
}

#[test]
fn proposes_an_experiment_from_real_events_and_recovers_it() {
    run(async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("intent.sqlite");
        let (tx, worker) = runtime::spawn_persistent(&path, DIM, 1).await.unwrap();
        tx.step(step(2, 7, 0, -1., true)).await.unwrap();
        tx.step(step(0, 3, 2, 0., false)).await.unwrap();
        tx.observe("world/1/1".into(), vec![0.; DIM], 1.)
            .await
            .unwrap();
        drop(tx);
        let b = worker.await.unwrap().unwrap();
        let goal = b.intent(0, budget(3)).unwrap();
        assert_eq!(
            (goal.target, goal.test_action, goal.first_action),
            (2, 7, 3)
        );
        assert_eq!(b.intent(2, budget(3)).unwrap().first_action, 7);
        assert_eq!(
            goal,
            storage::load_active(&path)
                .unwrap()
                .intent(0, budget(3))
                .unwrap()
        );
        assert_eq!(b.memory().total(), 3);
    });
}

#[test]
fn terminal_and_unreachable_states_do_not_invent_routes() {
    let mut b = Brain::new(DIM);
    assert_eq!(b.intent(0, budget(3)), Err(WorldError::Unknown));
    b.learn_transition(step(0, 0, 1, 1., true)).unwrap();
    b.learn_transition(step(1, 0, 2, 1., false)).unwrap();
    assert_eq!(
        b.world().plan(0, Goal::Reach(2), budget(3)),
        Err(WorldError::Unreachable)
    );
    assert_eq!(b.intent(7, budget(2)), Err(WorldError::Unknown));
}

#[test]
fn equal_reach_probability_prefers_arrival_over_another_loop() {
    let mut b = Brain::new(DIM);
    for t in [
        step(0, 0, 1, 1., false),
        step(1, 0, 0, 0., false),
        step(0, 1, 2, -1., true),
    ] {
        b.learn_transition(t).unwrap();
    }
    let p = b.world().plan(0, Goal::Reach(2), budget(4)).unwrap();
    assert_eq!(p.value, 1.);
    assert_eq!(p.action, Some(1));
    assert_eq!(
        b.world().plan(0, Goal::Return, budget(4)).unwrap().action,
        Some(0)
    );
}
