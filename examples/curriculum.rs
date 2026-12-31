//! Equal observation budgets. The learner never sees the unrequested labels.
use genesis::Brain;
const N: usize = 12;
const STEPS: usize = 72;

#[derive(Clone, Copy, Debug)]
enum Policy {
    Queue,
    Random,
    Shuffled,
    Fixed,
    Window,
    Persistent,
}

#[derive(Clone, Copy, Debug)]
enum World {
    Sparse,
    Uniform,
    Shift,
    Noise,
}

fn next(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed
}

fn run(policy: Policy, world: World, seed: u32) -> f64 {
    let mut env = seed.wrapping_mul(7919);
    let mut random = seed.wrapping_mul(100003);
    let mut roles: [usize; N] = std::array::from_fn(|i| i);
    for i in (1..N).rev() {
        roles.swap(i, (next(&mut env) >> 8) as usize % (i + 1));
    }
    let signs: [f32; N] = std::array::from_fn(|_| if next(&mut env) >> 31 == 0 { -1. } else { 1. });
    let inputs: [[f32; N]; N] = std::array::from_fn(|i| std::array::from_fn(|j| f32::from(i == j)));
    let keys: [String; N] = std::array::from_fn(|i| format!("task-{i}"));
    let topics = keys.each_ref().map(String::as_str);
    let mut brain = Brain::new(N);
    let mut order: [usize; N] = std::array::from_fn(|i| i);
    let mut error = 0.;
    for step in 0..STEPS {
        let choice = match policy {
            Policy::Queue => step % N,
            Policy::Random => (next(&mut random) >> 8) as usize % N,
            Policy::Shuffled => {
                if step % N == 0 {
                    for i in (1..N).rev() {
                        order.swap(i, (next(&mut random) >> 8) as usize % (i + 1));
                    }
                }
                order[step % N]
            }
            Policy::Fixed => brain.choose_fixed(&topics).unwrap().position,
            Policy::Window => brain.choose_window(&topics).unwrap().position,
            Policy::Persistent => brain.choose(&topics).unwrap().position,
        };
        let mut selected = (0., 0.);
        for i in 0..N {
            let prediction = brain.predict(&inputs[i]).unwrap();
            let target = match world {
                World::Sparse if roles[i] >= 3 => 0.05 * signs[i],
                World::Shift if step >= STEPS / 2 && roles[i] < 6 => -0.8 * signs[i],
                World::Noise if roles[i] < 4 => {
                    if next(&mut env) >> 31 == 0 {
                        -0.8
                    } else {
                        0.8
                    }
                }
                _ => 0.8 * signs[i],
            };
            error += f64::from((prediction - target).abs());
            if choice == i {
                selected = (target, prediction);
            }
        }
        let report = brain.experience(topics[choice], &inputs[choice], selected.0);
        assert_eq!(report.prediction, selected.1);
    }
    assert_eq!(brain.memory().total(), STEPS);
    error / (N * STEPS) as f64
}

fn main() {
    let start = if std::env::args().any(|a| a == "--holdout") {
        1001
    } else {
        1
    };
    println!("world,queue,random,shuffled,fixed,window,wins_vs_shuffled,wins_vs_fixed,persistent,wins_vs_window,ties,losses");
    for world in [World::Sparse, World::Uniform, World::Shift, World::Noise] {
        let mut sums = [0.; 6];
        let (mut wins, mut losses) = (0, 0);
        let (mut shuffled, mut fixed) = (0, 0);
        for seed in start..start + 32 {
            let errors = [
                Policy::Queue,
                Policy::Random,
                Policy::Shuffled,
                Policy::Fixed,
                Policy::Window,
                Policy::Persistent,
            ]
            .map(|p| run(p, world, seed));
            for (s, v) in sums.iter_mut().zip(errors) {
                *s += v / 32.;
            }
            wins += usize::from(errors[5] < errors[4]);
            losses += usize::from(errors[5] > errors[4]);
            shuffled += usize::from(errors[4] < errors[2]);
            fixed += usize::from(errors[4] < errors[3]);
        }
        let [q, r, s, f, a, p] = sums;
        let ties = 32 - wins - losses;
        println!("{world:?},{q:.5},{r:.5},{s:.5},{f:.5},{a:.5},{shuffled},{fixed},{p:.5},{wins},{ties},{losses}");
    }
}

#[test]
fn same_seed_and_budget_are_reproducible() {
    let score = run(Policy::Persistent, World::Noise, 31);
    assert_eq!(score, run(Policy::Persistent, World::Noise, 31));
    assert!((0.0..=2.0).contains(&score));
}
