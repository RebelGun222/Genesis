//! Frozen evaluation described in docs/WORLD_PROTOCOL.md.
//! Only the evaluator sees the true outcome distributions.
use genesis::{
    world::{Budget, Goal, Transition, DIM},
    Brain,
};
const N: usize = 6;
const A: usize = 3;
const H: usize = 4;
const RUNS: usize = 64;
const EPS: f64 = 1e-9;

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
struct Pair {
    quarters: u8,
    branches: [Transition; 2],
}
type Environment = [[Pair; A]; N];

fn generate(r: &mut Rng, delayed: bool) -> Environment {
    std::array::from_fn(|state| {
        std::array::from_fn(|action| Pair {
            quarters: 1 + r.draw(3),
            branches: std::array::from_fn(|_| {
                let next = r.draw(N as u64);
                let reward = (r.draw(9) as f32 - 4.) / 4.;
                let terminal = r.draw(4) == 0;
                Transition {
                    state: state as u8,
                    action: action as u8,
                    next,
                    terminal,
                    reward: if delayed && !terminal { 0. } else { reward },
                }
            }),
        })
    })
}

fn teach(
    brain: &mut Brain,
    env: &Environment,
    samples: usize,
    r: &mut Rng,
    totals: &mut [[f64; A]; N],
) {
    for _ in 0..samples {
        for p in env.iter().flatten() {
            let t = p.branches[usize::from(r.draw(4) >= p.quarters)];
            totals[t.state as usize][t.action as usize] += f64::from(t.reward);
            brain.learn_transition(t).unwrap();
        }
    }
}

// Exhaustive evaluation of all four policies under the true environment.
// Index 0 is uniform, 1 empirical greedy, 2 planner, 3 exact oracle.
type Policies = [[(usize, usize); N]; H];
fn evaluate(env: &Environment, policy: &Policies, state: usize, left: usize) -> [f64; 4] {
    let mut scores = [[0.; 4]; A];
    for (a, p) in env[state].iter().enumerate() {
        let first = f64::from(p.quarters) * 0.25;
        for (t, prob) in p.branches.iter().zip([first, 1. - first]) {
            let future = if t.terminal || left == 1 {
                [0.; 4]
            } else {
                evaluate(env, policy, t.next as usize, left - 1)
            };
            for (v, f) in scores[a].iter_mut().zip(future) {
                *v += prob * (f64::from(t.reward) + 0.95 * f);
            }
        }
    }
    let (greedy, planned) = policy[left - 1][state];
    [
        scores.iter().map(|s| s[0]).sum::<f64>() / A as f64,
        scores[greedy][1],
        scores[planned][2],
        scores
            .iter()
            .map(|s| s[3])
            .fold(f64::NEG_INFINITY, f64::max),
    ]
}

fn trial(r: &mut Rng, series: &str) -> [f64; 4] {
    let mut brain = Brain::new(DIM);
    let mut totals = [[0.; A]; N];
    let mut env = generate(r, series == "delayed");
    if series == "shift" {
        teach(&mut brain, &env, 6, r, &mut totals);
        env = generate(r, false);
    }
    teach(
        &mut brain,
        &env,
        if matches!(series, "sparse" | "shift") {
            2
        } else {
            8
        },
        r,
        &mut totals,
    );
    let before = brain.memory().episodes().to_vec();
    let policy: Policies = std::array::from_fn(|i| {
        std::array::from_fn(|s| {
            // Independent baseline. Every action has the same number of samples.
            let mut greedy = 0;
            for a in 1..A {
                if totals[s][a] > totals[s][greedy] {
                    greedy = a
                }
            }
            let b = Budget {
                depth: i as u8 + 1,
                ..Budget::default()
            };
            let plan = brain.world().plan(s as u8, Goal::Return, b).unwrap();
            assert!(plan.evaluations <= b.work);
            let action = plan.action.unwrap() as usize;
            if i == 0 {
                assert_eq!(action, greedy)
            }
            (greedy, action)
        })
    });
    assert_eq!(before, brain.memory().episodes());
    let mut result = [0.; 4];
    for start in 0..N {
        let scores = evaluate(&env, &policy, start, H);
        for (v, x) in result.iter_mut().zip(scores) {
            assert!(x.is_finite() && x <= scores[3] + EPS);
            *v += x / N as f64;
        }
    }
    result
}

fn main() {
    let seed = std::env::args()
        .nth(1)
        .expect("pass a hexadecimal seed or the implementation SHA");
    let mut r = Rng(u64::from_str_radix(seed.get(..16).unwrap_or(&seed), 16).expect("hex seed"));
    println!("world seed={:016x} runs={RUNS}", r.0);
    println!("series,random,greedy,planned,oracle,delta,wins,ties,losses");
    for name in ["stable", "delayed", "sparse", "shift"] {
        let mut avg = [0.; 4];
        let mut counts = [0; 3];
        for _ in 0..RUNS {
            let x = trial(&mut r, name);
            let diff = x[2] - x[1];
            counts[if diff > EPS {
                0
            } else if diff < -EPS {
                2
            } else {
                1
            }] += 1;
            for (m, y) in avg.iter_mut().zip(x) {
                *m += y / RUNS as f64
            }
        }
        let [a, b, c, d] = avg;
        let [win, tie, loss] = counts;
        println!(
            "{name},{a:.6},{b:.6},{c:.6},{d:.6},{:.6},{win},{tie},{loss}",
            c - b
        );
    }
}
