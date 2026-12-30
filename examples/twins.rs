//! Identical initial settings, different environments, identical final probe.
use genesis::{
    life::{live, Environment, Outcome},
    storage,
    world::{Budget, Transition, DIM},
    Brain,
};
use std::path::Path;

struct Fork(u8);
impl Environment for Fork {
    fn start(&self) -> u8 {
        0
    }
    fn available(&self, s: u8) -> u8 {
        if s == 0 {
            3
        } else {
            1
        }
    }
    fn outcome(&self, s: u8, a: u8) -> Outcome {
        if s == 0 {
            Outcome {
                next: a + 1,
                reward: 0.,
                terminal: false,
            }
        } else {
            Outcome {
                next: 0,
                reward: if s == self.0 + 1 { 1. } else { -1. },
                terminal: false,
            }
        }
    }
}

async fn train(path: &Path, side: u8, split: bool) -> Vec<u8> {
    let mut trace = vec![];
    for n in if split { &[7, 9][..] } else { &[16][..] } {
        let r = live(path, &Fork(side), *n, Budget::default())
            .await
            .unwrap();
        assert_eq!(r.cycles.len(), *n as usize);
        trace.extend(r.cycles.into_iter().map(|c| c.observation.action));
    }
    trace
}

fn main() {
    tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
        let dir=tempfile::tempdir().unwrap();
        let mut probes=vec![];
        for (i,(side,split)) in [(0,false),(0,true),(1,true)].into_iter().enumerate(){
            let path=dir.path().join(format!("{i}.sqlite"));
            let trace=train(&path,side,split).await;
            let b=storage::load_active(&path).unwrap();
            let d=b.decide(0,&[],Budget::default()).unwrap();
            let values:Vec<_>=d.forecast.as_ref().unwrap().alternatives.iter().map(|a|a.score).collect();
            println!("twins run={i} side={side} split={split} trace={trace:?} values={values:.4?} choice={}",d.action);
            probes.push((trace,d));
        }
        assert_eq!(probes[0],probes[1],"resume changed a deterministic trajectory");
        println!("twins different_choice={}",probes[1].1.action!=probes[2].1.action);
    });

    // Same action order, visits, successors and mean reward, different variance.
    for volatile in 0..=1 {
        let mut brain = Brain::new(DIM);
        for i in 0..8 {
            for a in 0..=1 {
                let reward = if a != volatile {
                    0.
                } else if i % 2 == 0 {
                    1.
                } else {
                    -1.
                };
                brain
                    .learn_transition(Transition {
                        state: 0,
                        action: a,
                        next: 1,
                        reward,
                        terminal: true,
                    })
                    .unwrap();
            }
        }
        brain
            .learn_transition(Transition {
                state: 2,
                action: 0,
                next: 0,
                reward: 0.,
                terminal: false,
            })
            .unwrap();
        let d = brain.decide(0, &[], Budget::default()).unwrap();
        let plan = d.forecast.unwrap();
        assert!(plan.alternatives.iter().all(|a| a.score == 0.));
        println!(
            "twins volatile={volatile} greedy={} choice={} drive={:?} bonus={:.6}",
            plan.action.unwrap(),
            d.action,
            d.inquiry.drive,
            d.bonus
        );
    }
}
