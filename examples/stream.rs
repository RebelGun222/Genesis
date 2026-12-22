//! Uses only the public 81ab6c4 interface so the same streams can run on both revisions.
use genesis::Brain;
use std::time::Instant;

const DIM: usize = 8;
const WARMUP: usize = 128;
const COUNT: usize = 1024;
const SEEDS: u32 = 8;

fn draw(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

#[derive(Clone, Copy, Debug)]
enum Task {
    Delayed,
    Reversal,
    Noisy,
    Nonlinear,
    Unpredictable,
}

// A stronger control than comparing solely to the old, misaligned training loop.
// Same normalized update as the direct readout, with no history, graph or archive.
#[derive(Default)]
struct Linear([f32; DIM]);

impl Linear {
    fn step(&mut self, x: &[f32; DIM], target: f32) -> f32 {
        let norm = x
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt()
            .max(f32::EPSILON);
        let raw: f32 = self.0.iter().zip(x).map(|(w, v)| w * (v / norm)).sum();
        let prediction = raw.clamp(-1., 1.);
        let rate = 0.18 + 0.57 * (target - prediction).abs().min(1.0);
        let correction = rate * (target - 0.9995 * raw);
        for (w, v) in self.0.iter_mut().zip(x) {
            *w = 0.9995 * *w + correction * (v / norm);
        }
        prediction
    }
}

fn trial(task: Task, seed: u32, linear: bool) -> (f64, f64) {
    let mut random = seed;
    let mut model = Brain::new(DIM);
    let mut control = Linear::default();
    let mut step = |name: &str, x: &[f32; DIM], y: f32| {
        if linear {
            control.step(x, y)
        } else {
            model.experience(name, x, y).prediction
        }
    };
    let mut total = 0.0;
    let mut calls = 0;
    let start = Instant::now();
    for i in 0..(WARMUP + COUNT) {
        let n = draw(&mut random);
        let mut x = [0.0; DIM];
        let sign = if n & 1 == 0 { 1.0 } else { -1.0 };
        let target = match task {
            Task::Delayed => {
                let mut cue = [0.0; DIM];
                cue[(n & 1) as usize] = 1.0;
                step("cue", &cue, 0.0);
                calls += 1;
                x[2] = 1.0;
                sign * 0.8
            }
            Task::Reversal => {
                x[(n as usize) % DIM] = 1.0;
                if (i / 64) % 2 == 0 {
                    sign * 0.8
                } else {
                    -sign * 0.8
                }
            }
            Task::Noisy => {
                x[(n as usize) % DIM] = 1.0;
                sign * 0.6 + ((draw(&mut random) % 401) as f32 - 200.0) / 1000.0
            }
            Task::Unpredictable => {
                x[0] = 1.;
                sign * 0.8
            }
            Task::Nonlinear => {
                x[0] = sign;
                x[1] = if n & 2 == 0 { 1.0 } else { -1.0 };
                0.75 * x[0] * x[1]
            }
        };
        let prediction = step("query", &x, target);
        calls += 1;
        if i >= WARMUP {
            total += f64::from(prediction - target).abs();
        }
    }
    (
        total / COUNT as f64,
        start.elapsed().as_secs_f64() * 1e6 / f64::from(calls),
    )
}

fn main() {
    let linear = std::env::args().any(|a| a == "--linear");
    let offset = if std::env::args().any(|a| a == "--holdout") {
        1000
    } else {
        0
    };
    println!("task,mean_mae,min_mae,max_mae,median_us_per_event");
    for task in [
        Task::Delayed,
        Task::Reversal,
        Task::Noisy,
        Task::Nonlinear,
        Task::Unpredictable,
    ] {
        let trials: Vec<_> = (1..=SEEDS)
            .map(|s| trial(task, 7919 * (s + offset), linear))
            .collect();
        let mean = trials.iter().map(|t| t.0).sum::<f64>() / f64::from(SEEDS);
        let low = trials.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
        let high = trials.iter().map(|t| t.0).fold(0.0, f64::max);
        let mut us: Vec<_> = trials.iter().map(|t| t.1).collect();
        us.sort_by(f64::total_cmp);
        let mid = us.len() / 2;
        let median = (us[mid - 1] + us[mid]) / 2.0;
        println!("{task:?},{mean:.5},{low:.5},{high:.5},{median:.3}");
    }
}
