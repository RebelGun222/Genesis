//! Frozen protocol in docs/LANGUAGE_PROTOCOL.md. No evaluation labels reach the model.
use genesis::language::{Dialogue, Response, Verdict};

struct Random(u64);
impl Random {
    fn number(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = ((u128::from(self.number()) * (i as u128 + 1)) >> 64) as usize;
            x.swap(i, j);
        }
    }
}

#[derive(Default)]
struct Score {
    hits: usize,
    loss: f64,
}

fn world(rng: &mut Random, exceptions: bool) -> [Score; 3] {
    let mut votes = [[0i32; 2]; 2];
    let mut models = [Dialogue::without_class_features(), Dialogue::default()];
    let signs = [rng.number() & 1 == 0, rng.number() & 1 == 0];
    let mut names: Vec<_> = (0..24).map(|i| format!("объект{i}")).collect();
    rng.shuffle(&mut names);
    let mut train = Vec::new();
    let mut test = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let group = i / 12;
        for m in &mut models {
            let reply = m.respond(&format!("{name} — группа{group}")).unwrap();
            assert!(matches!(reply, Response::Learned { .. }));
        }
        for (k, (skill, sign)) in ["летать", "нырять"].into_iter().zip(signs).enumerate()
        {
            // Subject names have already been permuted. In the stress control
            // flip two of eight training objects and one of four test objects.
            let yes = sign ^ (group == 1) ^ (exceptions && i % 4 == 0);
            if i % 12 < 8 {
                votes[group][k] += if yes { 1 } else { -1 };
                let negation = if yes { "" } else { "не " };
                train.push(format!("{name} {negation}умеет {skill}"));
            } else {
                test.push((format!("{name} умеет {skill}?"), yes, group, k));
            }
        }
    }
    rng.shuffle(&mut train);
    for line in train {
        for m in &mut models {
            assert!(matches!(
                m.respond(&line).unwrap(),
                Response::Learned { .. }
            ));
        }
    }
    let [plain, shared] = models.map(|mut m| {
        let mut score = Score::default();
        for (q, yes, _, _) in &test {
            assert!(
                matches!(m.respond(q).unwrap(),Response::Answer(a) if a.verdict==Verdict::Unknown)
            );
            let Response::Guess { score: value, .. } =
                m.respond(&format!("Предположи {q}")).unwrap()
            else {
                panic!("missing forecast")
            };
            assert!(value.is_finite());
            score.hits += usize::from((value > 0.) == *yes);
            score.loss += (f64::from(value) - if *yes { 1. } else { -1. }).abs();
        }
        assert_eq!(m.episodes(), 56);
        score
    });
    let mut majority = Score::default();
    for (_, yes, group, k) in test {
        if (votes[group][k] > 0) == yes {
            majority.hits += 1;
        } else {
            majority.loss += 2.;
        }
    }
    [plain, shared, majority]
}
fn main() {
    let seed = std::env::args()
        .nth(1)
        .expect("hex seed or implementation SHA");
    let seed = u64::from_str_radix(seed.get(..16).unwrap_or(&seed), 16).unwrap();
    run(Random(seed), false);
    println!("exceptions=25%");
    run(Random(seed), true);
}
fn run(mut rng: Random, exceptions: bool) {
    println!("transfer seed={:016x} worlds=32 probes=512", rng.0);
    let mut totals = [Score::default(), Score::default(), Score::default()];
    let (mut wins, mut ties, mut losses) = (0, 0, 0);
    for _ in 0..32 {
        let scores = world(&mut rng, exceptions);
        match scores[1].hits.cmp(&scores[0].hits) {
            std::cmp::Ordering::Greater => wins += 1,
            std::cmp::Ordering::Equal => ties += 1,
            std::cmp::Ordering::Less => losses += 1,
        }
        for (acc, s) in totals.iter_mut().zip(scores) {
            acc.hits += s.hits;
            acc.loss += s.loss;
        }
    }
    for (name, t) in ["without_class", "with_class", "majority"]
        .into_iter()
        .zip(totals)
    {
        println!(
            "{name} correct={} accuracy={:.6} mae={:.6}",
            t.hits,
            t.hits as f64 / 512.,
            t.loss / 512.
        );
    }
    println!("wins={wins} ties={ties} losses={losses}");
}
