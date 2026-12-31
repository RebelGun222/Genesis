//! Paired prequential evaluation. Only the evaluator sees the probabilities.
use genesis::{
    world::{Budget, Goal, Transition, DIM},
    Brain,
};
const RUNS: usize = 64;
const ROUNDS: usize = 32;
const CASES: usize = RUNS * ROUNDS / 2;

struct Rng(u64);
impl Rng {
    fn draw(&mut self, n: u64) -> u8 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) as u128 * n as u128) >> 64) as u8
    }
}

#[derive(Default, Copy, Clone)]
struct Stats {
    // Exact units of 0.01 discounted reward to avoid roundoff in ties.
    cents: i32,
    win: usize,
    loss: usize,
    work: usize,
    peak: usize,
}

fn trial(r: &mut Rng, series: &str, totals: &mut [Stats; 3]) -> (usize, usize) {
    let mut b = Brain::new(DIM);
    let q = Budget::default();
    let mut rewards = [0; 3];
    let (mut branched, mut short) = (0, 0);
    let initial = r.draw(2);
    for round in 0..ROUNDS {
        let winner = initial
            ^ match series {
                "shift" => u8::from(round >= 16),
                "recurring" => ((round / 8) % 2) as u8,
                _ => 0,
            };
        let percent = |a| {
            if series == "noise" {
                50
            } else if a == winner {
                80
            } else {
                20
            }
        };
        if round >= ROUNDS / 2 {
            let world = b.world();
            let base = world.plan(0, Goal::Return, q).unwrap();
            let adaptive = world.adaptive_plan(0, Goal::Return, q).unwrap();
            let d = b.decide(0, &[], q).unwrap();
            branched += usize::from(!world.branches().is_empty());
            short += usize::from(d.depth < q.depth);
            let choices = [
                (base.action.unwrap(), base.evaluations),
                (adaptive.action.unwrap(), adaptive.evaluations),
                (d.action, d.forecast.unwrap().evaluations),
            ];
            for ((action, work), (reward, stats)) in choices
                .into_iter()
                .zip(rewards.iter_mut().zip(totals.iter_mut()))
            {
                assert!(action < 2 && work <= q.work);
                *reward += (2 * i32::from(percent(action)) - 100) * 95 / 100;
                stats.work += work;
                stats.peak = stats.peak.max(work);
            }
        }
        // Identical passive exposure, independent of the policies' decisions.
        for a in 0..2 {
            b.learn_transition(Transition {
                state: 0,
                action: a,
                next: a + 1,
                reward: 0.,
                terminal: false,
            })
            .unwrap();
            let reward = if r.draw(100) < percent(a) { 1. } else { -1. };
            b.learn_transition(Transition {
                state: a + 1,
                action: 0,
                next: 3,
                reward,
                terminal: true,
            })
            .unwrap();
        }
    }
    for (stats, reward) in totals.iter_mut().zip(rewards) {
        stats.cents += reward;
        stats.win += usize::from(reward > rewards[0]);
        stats.loss += usize::from(reward < rewards[0]);
    }
    (branched, short)
}

fn main() {
    let seed = std::env::args()
        .nth(1)
        .expect("pass first implementation SHA or hex seed");
    let mut r = Rng(u64::from_str_radix(seed.get(..16).unwrap_or(&seed), 16).expect("hex seed"));
    println!(
        "plasticity seed={:016x} runs={RUNS} decisions={CASES} per series",
        r.0
    );
    println!("series,policy,return,wins,ties,losses,mean_work,peak");
    for series in ["stable", "shift", "recurring", "noise"] {
        let mut totals = [Stats::default(); 3];
        let (mut branches, mut shortened) = (0, 0);
        for _ in 0..RUNS {
            let (n, s) = trial(&mut r, series, &mut totals);
            branches += n;
            shortened += s;
        }
        for (name, t) in ["plan", "adaptive", "decide"].into_iter().zip(totals) {
            println!(
                "{series},{name},{:.6},{},{},{},{:.3},{}",
                f64::from(t.cents) / (100 * CASES) as f64,
                t.win,
                RUNS - t.win - t.loss,
                t.loss,
                t.work as f64 / CASES as f64,
                t.peak
            );
        }
        println!("{series} decisions_with_branch={branches} shortened={shortened}");
    }
}
