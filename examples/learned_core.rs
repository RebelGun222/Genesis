//! Frozen experiment from docs/CORE_PROTOCOL.md. All task structure lives here.
use genesis::core_net::{Corpus, Model};
use std::collections::BTreeSet;

const K: usize = 12;
struct Generator(u64);
impl Generator {
    // Independent xorshift64* stream for the synthetic data.
    fn pick(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(2685821657736338717) as u128 * n as u128) >> 64) as usize
    }
    fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            x.swap(i, self.pick(i + 1));
        }
    }
}
struct Split {
    rng: Generator,
    keys: Vec<usize>,
    values: Vec<usize>,
    seen: BTreeSet<Vec<usize>>,
}
struct Row {
    input: Vec<usize>,
    a: usize,
    b: usize,
}
impl Row {
    fn query(&self) -> usize {
        *self.input.last().unwrap()
    }
    fn fixed(&self) -> usize {
        self.input[self.input.iter().position(|&i| i == self.query()).unwrap() + 1]
    }
}
impl Split {
    fn new(seed: u64) -> Self {
        let mut rng = Generator(if seed == 0 { 1 } else { seed });
        let mut keys: Vec<_> = (0..K).collect();
        let mut values: Vec<_> = (K..2 * K).collect();
        rng.shuffle(&mut keys);
        rng.shuffle(&mut values);
        Self {
            rng,
            keys,
            values,
            seen: BTreeSet::new(),
        }
    }
    fn sample(&mut self, n: usize, len: usize, held: bool) -> Vec<Row> {
        let mut rows = Vec::new();
        let (start, width) = if held { (0, 4) } else { (4, 8) };
        while rows.len() < n {
            let mut ids: Vec<_> = (0..K).collect();
            self.rng.shuffle(&mut ids);
            let mut input = Vec::new();
            for &i in &ids[..len] {
                let a = self.rng.pick(width);
                let b = (a + 1 + self.rng.pick(width - 1)) % width;
                input.extend([
                    self.keys[i],
                    self.values[(i + start + a) % K],
                    self.values[(i + start + b) % K],
                ]);
            }
            let q = self.rng.pick(len) * 3;
            let (a, b) = (input[q + 1], input[q + 2]);
            input.push(input[q]);
            if self.seen.insert(input.clone()) {
                rows.push(Row { input, a, b });
            }
        }
        rows
    }
}

fn corpus(rows: &[Row], answers: impl Iterator<Item = usize>) -> Corpus {
    let words: Vec<_> = (0..2 * K).map(|i| format!("w{i:02}")).collect();
    let mut c = Corpus::default();
    for (r, y) in rows.iter().zip(answers) {
        let input: Vec<_> = r.input.iter().map(|&i| words[i].as_str()).collect();
        c.push(&input, &words[y]).unwrap();
    }
    c
}
fn paired(rows: &[Row]) -> (Corpus, Corpus) {
    (
        corpus(rows, rows.iter().map(|r| r.a)),
        corpus(rows, rows.iter().map(|r| r.b)),
    )
}
fn modes(train: &[Row], label: fn(&Row) -> usize) -> [usize; K] {
    let mut counts = [[0usize; 2 * K]; K];
    for r in train {
        counts[r.query()][label(r)] += 1;
    }
    counts.map(|freq| (K..2 * K).max_by_key(|&i| freq[i]).unwrap())
}
fn compare(seed: u64) {
    let mut split = Split::new(seed);
    let train = split.sample(4096, 3, false);
    let (a, b) = paired(&train);
    let mut perm: Vec<_> = train.iter().map(|r| r.a).collect();
    split.rng.shuffle(&mut perm);
    let shuffled = corpus(&train, perm.into_iter());
    let ma = modes(&train, |r| r.a);
    let mb = modes(&train, |r| r.b);
    let initial = Model::new(&a, seed).unwrap();
    let trained = |c: &Corpus| {
        let mut net = initial.clone();
        net.train(c, 1024).unwrap();
        net
    };
    let (na, nb, control) = (trained(&a), trained(&b), trained(&shuffled));
    for (name, len, held) in [("seen", 3, false), ("held", 3, true), ("long", 6, true)] {
        let rows = split.sample(512, len, held);
        let (x, y) = paired(&rows);
        print!("{seed:016x}\t{name}");
        for (one, two, mean) in [
            (&na, &nb, false),
            (&initial, &initial, false),
            (&na, &nb, true),
        ] {
            let (sa, ha) = one.evaluate(&x, mean).unwrap();
            let (sb, hb) = two.evaluate(&y, mean).unwrap();
            let both = ha.iter().zip(&hb).filter(|(u, v)| **u && **v).count();
            print!(
                "\t{}\t{}\t{}\t{:.6}\t{:.6}",
                sa.hits, sb.hits, both, sa.mean_loss, sb.mean_loss
            );
        }
        let (sc, _) = control.evaluate(&x, false).unwrap();
        print!("\t{}\t{:.6}", sc.hits, sc.mean_loss);
        for fixed in [false, true] {
            let mut hits = [0; 3];
            for r in &rows {
                let ha = if fixed { r.fixed() } else { ma[r.query()] } == r.a;
                let hb = if fixed { r.fixed() } else { mb[r.query()] } == r.b;
                hits[0] += usize::from(ha);
                hits[1] += usize::from(hb);
                hits[2] += usize::from(ha && hb);
            }
            print!("\t{}\t{}\t{}", hits[0], hits[1], hits[2]);
        }
        println!();
    }
}
fn main() {
    let seed = u64::from_str_radix(
        &std::env::args()
            .nth(1)
            .expect("pass first 16 hex digits of implementation commit"),
        16,
    )
    .unwrap();
    print!("seed\tsplit");
    for tag in ["trained", "frozen", "uniform"] {
        for m in ["a", "b", "both", "nll_a", "nll_b"] {
            print!("\t{tag}_{m}");
        }
    }
    println!("\tshuffled_a\tshuffled_nll\tmode_a\tmode_b\tmode_both\tfixed_a\tfixed_b\tfixed_both");
    for i in 0..3 {
        compare(seed.wrapping_add(i));
    }
}
#[test]
fn split_is_disjoint_and_labels_match_distinct_query_values() {
    let mut s = Split::new(73);
    let mut pairs = BTreeSet::new();
    for (held, len) in [(false, 3), (true, 3), (true, 6)] {
        let rows = s.sample(512, len, held);
        for r in rows {
            let mut keys = BTreeSet::new();
            for triple in r.input.as_chunks::<3>().0 {
                assert!(keys.insert(triple[0]));
                assert_ne!(triple[1], triple[2]);
                if triple[0] == r.query() {
                    assert_eq!((r.a, r.b), (triple[1], triple[2]));
                }
                for &v in &triple[1..] {
                    let p = (triple[0], v);
                    if held {
                        assert!(!pairs.contains(&p));
                    } else {
                        pairs.insert(p);
                    }
                }
            }
            assert_eq!(keys.len(), len);
            assert!(keys.contains(&r.query()));
        }
    }
    assert_eq!(s.seen.len(), 3 * 512);
}
