//! Supplement after the paired test. Vary target position, keeping prompts,
//! initial weights, examples, optimisation and evaluation budget identical.
use genesis::core_net::{Corpus, Model};
use std::collections::BTreeSet;

const K: usize = 12;
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn pick(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 as u128 * n as u128) >> 64) as usize
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.pick(i + 1));
        }
    }
}
fn experiment(seed: u64) {
    let mut rng = Rng(seed);
    let mut values: Vec<_> = (K..2 * K).collect();
    let mut keys: Vec<_> = (0..K).collect();
    rng.shuffle(&mut keys);
    rng.shuffle(&mut values);
    let words: Vec<_> = (0..2 * K).map(|i| format!("w{i:02}")).collect();
    let mut prompts = BTreeSet::new();
    let mut sample = |n: usize, count: usize, held: bool| {
        let mut sets: [Corpus; 4] = Default::default();
        for _ in 0..n {
            let mut ids: Vec<_> = (0..K).collect();
            rng.shuffle(&mut ids);
            let mut input = Vec::new();
            for &id in &ids[..count] {
                input.push(words[keys[id]].as_str());
                let mut offsets: Vec<_> = if held {
                    (0..4).collect()
                } else {
                    (4..K).collect()
                };
                rng.shuffle(&mut offsets);
                for &off in &offsets[..4] {
                    input.push(words[values[(id + off) % K]].as_str());
                }
            }
            let q = rng.pick(count) * 5;
            input.push(input[q]);
            assert!(prompts.insert(input.clone()));
            for (i, set) in sets.iter_mut().enumerate() {
                set.push(&input, input[q + i + 1]).unwrap();
            }
        }
        sets
    };
    let train = sample(4096, 3, false);
    let eval = [
        ("seen", sample(512, 3, false)),
        ("held", sample(512, 3, true)),
        ("long", sample(512, 6, true)),
    ];
    let init = Model::new(&train[0], seed).unwrap();
    for (i, data) in train.iter().enumerate() {
        let mut net = init.clone();
        net.train(data, 1024).unwrap();
        for (split, tests) in &eval {
            let (s, _) = net.evaluate(&tests[i], false).unwrap();
            let (uniform, _) = net.evaluate(&tests[i], true).unwrap();
            println!(
                "{seed:016x}\t{}\t{split}\t{}\t{:.6}\t{}\t{:.6}",
                i + 1,
                s.hits,
                s.mean_loss,
                uniform.hits,
                uniform.mean_loss
            );
        }
    }
}
fn main() {
    let seed = u64::from_str_radix(
        &std::env::args()
            .nth(1)
            .expect("provide the original core seed"),
        16,
    )
    .unwrap();
    println!("seed\tdistance\tsplit\thits\tnll\tuniform_hits\tuniform_nll");
    for i in 0..3 {
        experiment(seed.wrapping_add(i));
    }
}
