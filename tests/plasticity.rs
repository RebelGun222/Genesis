use genesis::{plasticity::Change, runtime, storage, world::*, Brain};

fn step(reward: f32) -> Transition {
    Transition {
        state: 0,
        action: 0,
        next: 0,
        reward,
        terminal: false,
    }
}

#[test]
fn branch_is_local_and_temporary_and_forecasts_precede_updates() {
    let mut b = Brain::new(DIM);
    let q = Budget {
        depth: 1,
        ..Budget::default()
    };
    b.learn_transition(Transition {
        action: 1,
        ..step(0.)
    })
    .unwrap();
    for _ in 0..12 {
        b.learn_transition(step(1.)).unwrap();
    }
    for _ in 0..2 {
        assert_eq!(
            b.learn_transition(step(-1.)).unwrap().change,
            Change::Unchanged
        );
    }
    let change = b.learn_transition(step(-1.)).unwrap();
    assert_eq!(change.change, Change::Created);
    assert_eq!(change.adaptive_reward, change.predicted_reward);
    let xs = b.memory().episodes().to_vec();
    let beliefs = b.knowledge().beliefs().to_vec();
    let topology = b.world().branches().clone();
    assert_eq!(topology.len(), 1);
    assert_eq!(topology[&(0, 0)].support, 3);
    assert!((topology[&(0, 0)].gain - 4.8).abs() < 1e-10);
    assert_eq!(b.world().plan(0, Goal::Return, q).unwrap().action, Some(0));
    for _ in 0..16 {
        let p = b.world().adaptive_plan(0, Goal::Return, q).unwrap();
        assert_eq!((p.action, p.evaluations), (Some(1), 4));
        assert_eq!(b.decide(0, &[], q).unwrap().action, 1);
    }
    assert_eq!(b.memory().episodes(), xs);
    assert_eq!(b.knowledge().beliefs(), beliefs);
    assert_eq!(b.world().branches(), &topology);
    let r = b.learn_transition(step(-1.)).unwrap();
    assert_eq!(r.adaptive_reward, Some(-1.));
    assert_ne!(r.predicted_reward, r.adaptive_reward);
    let mut retired = 0;
    for _ in 4..HISTORY {
        retired += usize::from(b.learn_transition(step(-1.)).unwrap().change == Change::Retired);
    }
    assert_eq!(retired, 1);
    assert!(b.world().branches().is_empty());
    assert_eq!(b.memory().total(), 13 + HISTORY);
    assert_eq!(
        b.world().plan(0, Goal::Return, q),
        b.world().adaptive_plan(0, Goal::Return, q)
    );
}

#[test]
fn topology_tracks_next_state_and_terminal_independently_of_reward() {
    for changed in [
        Transition {
            next: 2,
            ..step(0.)
        },
        Transition {
            terminal: true,
            ..step(0.)
        },
    ] {
        let mut b = Brain::new(DIM);
        let old = Transition {
            next: 1,
            ..step(0.)
        };
        let changed = if changed.terminal {
            Transition { next: 1, ..changed }
        } else {
            changed
        };
        for _ in 0..8 {
            b.learn_transition(old).unwrap();
        }
        for _ in 0..5 {
            b.learn_transition(changed).unwrap();
        }
        let r = b.learn_transition(old).unwrap();
        assert_eq!(r.adaptive_probability, Some(0.));
        assert_eq!(r.outcome_probability, Some(8. / 13.));
        // Gain drops from 40/13 to (48/14)*(5/6)^2 = 50/21, below 2.5.
        assert_eq!(r.change, Change::Retired);
        assert!(b.world().branches().is_empty());
        if !changed.terminal {
            let plan = b
                .world()
                .adaptive_plan(0, Goal::Reach(2), Budget::default())
                .unwrap();
            assert_eq!(plan.value, 5. / 14.);
            for _ in 0..4 {
                b.learn_transition(changed).unwrap();
            }
            let fresh = b
                .world()
                .adaptive_plan(0, Goal::Reach(2), Budget::default())
                .unwrap();
            assert_eq!(fresh.value, 9. / 10.);
        }
    }
}

#[test]
fn pressure_is_bounded_reversible_and_cannot_override_a_limit() {
    let mut b = Brain::new(DIM);
    for i in 0..HISTORY {
        b.learn_transition(step(if i % 2 == 0 { 1. } else { -1. }))
            .unwrap();
        assert!(b.world().branches().is_empty());
    }
    let q = Budget::default();
    let d = b.decide(0, &[], q).unwrap();
    assert_eq!(d.depth, 2);
    assert_eq!(d.forecast.unwrap().evaluations, 2 * HISTORY);
    assert!(d.regulation.exploration_scale() < 0.5);
    assert_eq!(b.decide(0, &[], Budget { depth: 1, ..q }).unwrap().depth, 1);
    assert_eq!(
        b.decide(0, &[], Budget { depth: 9, ..q }),
        Err(WorldError::Budget)
    );
    assert_eq!(
        b.decide(0, &[], Budget { work: 63, ..q }),
        Err(WorldError::Exhausted(63))
    );
    for _ in 0..HISTORY {
        b.learn_transition(step(1.)).unwrap();
    }
    let recovered = b.decide(0, &[], q).unwrap();
    assert_eq!(recovered.depth, 4);
    assert_eq!(recovered.regulation.pressure, 0.);
    assert_eq!(recovered.forecast.unwrap().evaluations, 4 * HISTORY);
}

#[test]
fn active_and_full_restore_same_graph_and_regulation_with_interleaved_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("genesis.sqlite");
    let mut control = Brain::new(DIM);
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            let (tx, worker) = runtime::spawn_persistent(&path, DIM, 2).await.unwrap();
            for i in 0..40 {
                for a in [1, 0] {
                    let t = Transition {
                        action: a,
                        ..step(if (a == 0 && i < 35) || (a == 1 && i % 2 == 0) {
                            1.
                        } else {
                            -1.
                        })
                    };
                    let r = control.learn_transition(t).unwrap();
                    assert_eq!(r.change, tx.step(t).await.unwrap().change);
                }
                if i % 5 == 0 {
                    control.try_experience("world/0/0", &[0.; DIM], 0.).unwrap();
                    tx.observe("world/0/0".into(), vec![0.; DIM], 0.)
                        .await
                        .unwrap();
                }
            }
            drop(tx);
            worker.await.unwrap().unwrap();
        });
    assert_eq!(control.world().branches().len(), 1);
    assert!(control.world().regulation().pressure > 0.);
    for b in [
        storage::load(&path).unwrap(),
        storage::load_active(&path).unwrap(),
    ] {
        assert_eq!(b.memory().total(), 88);
        assert_eq!(b.world().branches(), control.world().branches());
        assert_eq!(
            b.decide(0, &[], Budget::default()).unwrap(),
            control.decide(0, &[], Budget::default()).unwrap()
        );
        assert_eq!(
            b.intent(0, Budget::default()),
            control.intent(0, Budget::default())
        );
    }
}

#[test]
fn incremental_gain_agrees_with_direct_squared_errors_on_rolling_histories() {
    // Refit both segment means from scratch for each candidate cut.
    fn cost(data: &[Transition]) -> f64 {
        let n = data.len() as f64;
        let reward = data.iter().map(|t| f64::from(t.reward)).sum::<f64>() / n;
        let mut counts = [0.; 8];
        for t in data {
            counts[2 * usize::from(t.next) + usize::from(t.terminal)] += 1.;
        }
        let residual = data
            .iter()
            .map(|t| (f64::from(t.reward) - reward).powi(2))
            .sum::<f64>();
        0.5 * (residual + counts.into_iter().map(|x| x * (1. - x / n)).sum::<f64>())
    }
    let mut b = Brain::new(DIM);
    let mut data = vec![];
    let mut seen = [false; 2];
    for i in 0..200 {
        let t = Transition {
            next: ((i / 11 + i / 4) % 4) as u8,
            terminal: i % 7 > 2,
            ..step(if i % 29 < 12 { 0.75 } else { -0.5 })
        };
        b.learn_transition(t).unwrap();
        data.push(t);
        let tail = &data[data.len().saturating_sub(HISTORY)..];
        let best = (3..=tail.len().saturating_sub(3))
            .map(|cut| cost(tail) - cost(&tail[..cut]) - cost(&tail[cut..]))
            .fold(0., f64::max);
        let branch = b.world().branches().get(&(0, 0));
        seen[usize::from(branch.is_some())] = true;
        if let Some(branch) = branch {
            let cut = tail.len() - branch.support;
            assert!(branch.gain >= 2.5 && (best - branch.gain).abs() < 1e-10);
            assert!((cost(tail) - cost(&tail[..cut]) - cost(&tail[cut..]) - best).abs() < 1e-10);
        } else {
            assert!(best <= 2.5 + 1e-10);
        }
    }
    assert_eq!(seen, [true, true]);
}
