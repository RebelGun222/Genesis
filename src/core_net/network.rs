//! Recurrent causal encoder, a single attention read and a full vocabulary softmax.
//! Layer offsets are shared by parameters, both Adam moments and gradients.
use super::Random;
use serde::{Deserialize, Serialize};

const D: usize = 24;
type Vector = [f32; D];
const ZERO: Vector = [0.; D];
const N: usize = D * D;
const REC: usize = 2 * N;
const QUERY: usize = 3 * N;
const KEY: usize = 4 * N;
const VALUE: usize = 5 * N;
const TABLE: usize = 6 * N;
// Per word: input embedding, read projection, final-state projection and bias.
const ROW: usize = 3 * D + 1;
fn row(i: usize) -> usize {
    TABLE + i * ROW
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Net {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    pub steps: u64,
}

#[derive(Default)]
struct Frame {
    h: Vector,
    key: Vector,
    value: Vector,
}
struct Tape {
    frames: Vec<Frame>,
    query: Vector,
    attention: Vec<f32>,
    read: Vector,
    p: Vec<f32>,
    log_z: f32,
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn project(out: &mut Vector, w: &[f32], start: usize, x: &Vector) {
    for (a, r) in out.iter_mut().zip(w[start..start + N].as_chunks::<D>().0) {
        *a += dot(r, x);
    }
}
fn back(w: &[f32], g: &mut [f32], start: usize, x: &Vector, dy: &Vector, dx: &mut [f32]) {
    for (i, &d) in dy.iter().enumerate() {
        let off = start + i * D;
        for j in 0..D {
            g[off + j] += d * x[j];
            dx[j] += d * w[off + j];
        }
    }
}
fn softmax(x: &mut [f32]) -> f32 {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for a in x.iter_mut() {
        *a = (*a - max).exp();
        sum += *a;
    }
    for a in x {
        *a /= sum;
    }
    max + sum.ln()
}
impl Net {
    pub fn new(init: &mut Random) -> Self {
        let mut w = Vec::new();
        for scale in [0.85, 0.85, 0.4, 1.35, 1.35, 1.] {
            w.extend((0..N).map(|_| init.symmetric() * scale * (3. / D as f32).sqrt()));
        }
        Self {
            w,
            m: vec![0.; TABLE],
            v: vec![0.; TABLE],
            steps: 0,
        }
    }
    pub fn size(&self) -> usize {
        self.w.len()
    }
    pub fn expand(&mut self, n: usize, init: &mut Random) {
        while self.w.len() < row(n) {
            self.w.extend((0..3 * D).map(|_| init.symmetric() * 0.35));
            self.w.push(0.);
        }
        self.m.resize(row(n), 0.);
        self.v.resize(row(n), 0.);
    }
    pub fn valid(&self, n: usize) -> bool {
        [&self.w, &self.m, &self.v]
            .iter()
            .all(|x| x.len() == row(n) && x.iter().all(|a| a.is_finite()))
            && self.v.iter().all(|&a| a >= 0.)
    }
    fn embedding(&self, id: usize) -> &Vector {
        self.w[row(id)..row(id) + D].try_into().unwrap()
    }
    fn logit(&self, i: usize, read: &Vector, h: &Vector) -> f32 {
        let w = &self.w[row(i)..];
        dot(&w[D..2 * D], read) + dot(&w[2 * D..3 * D], h) + w[3 * D]
    }
    fn forward(&self, input: &[usize], uniform: bool) -> Tape {
        let mut query = ZERO;
        project(
            &mut query,
            &self.w,
            QUERY,
            self.embedding(*input.last().unwrap()),
        );
        let mut frames = Vec::<Frame>::with_capacity(input.len());
        let mut attention = Vec::with_capacity(input.len());
        for (t, &id) in input.iter().enumerate() {
            let mut f = Frame {
                h: *self.embedding(id),
                ..Default::default()
            };
            for (lag, &prev) in input[..t].iter().rev().take(2).enumerate() {
                project(&mut f.h, &self.w, lag * N, self.embedding(prev));
            }
            if let Some(prev) = frames.last() {
                project(&mut f.h, &self.w, REC, &prev.h);
            }
            f.h = f.h.map(f32::tanh);
            project(&mut f.key, &self.w, KEY, &f.h);
            project(&mut f.value, &self.w, VALUE, &f.h);
            attention.push(if uniform {
                0.
            } else {
                dot(&query, &f.key) / (D as f32).sqrt()
            });
            frames.push(f);
        }
        softmax(&mut attention);
        let mut read = ZERO;
        for (f, &a) in frames.iter().zip(&attention) {
            for (r, v) in read.iter_mut().zip(f.value) {
                *r += a * v;
            }
        }
        let last = &frames.last().unwrap().h;
        let mut p: Vec<_> = (0..(self.size() - TABLE) / ROW)
            .map(|i| self.logit(i, &read, last))
            .collect();
        let log_z = softmax(&mut p);
        Tape {
            frames,
            query,
            attention,
            read,
            p,
            log_z,
        }
    }
    pub fn score(&self, input: &[usize], y: usize, uniform: bool) -> (usize, f32, f32) {
        let t = self.forward(input, uniform);
        let best = (0..t.p.len())
            .max_by(|&a, &b| t.p[a].total_cmp(&t.p[b]))
            .unwrap();
        (
            best,
            t.p[best],
            t.log_z - self.logit(y, &t.read, &t.frames.last().unwrap().h),
        )
    }
    fn accumulate(&self, input: &[usize], y: usize, g: &mut [f32]) {
        let t = self.forward(input, false);
        let last = &t.frames.last().unwrap().h;
        let (mut dr, mut dh, mut dq) = (ZERO, ZERO, ZERO);
        for (i, p) in t.p.iter().enumerate() {
            let d = p - f32::from(i == y);
            let r = row(i);
            for j in 0..D {
                g[r + D + j] += d * t.read[j];
                g[r + 2 * D + j] += d * last[j];
                dr[j] += d * self.w[r + D + j];
                dh[j] += d * self.w[r + 2 * D + j];
            }
            g[r + 3 * D] += d;
        }
        // Softmax couples every position through the expected value of dL/da.
        let expected = dot(&dr, &t.read);
        for (i, f) in t.frames.iter().enumerate().rev() {
            let a = t.attention[i];
            let ds = a * (dot(&dr, &f.value) - expected) / (D as f32).sqrt();
            for (d, k) in dq.iter_mut().zip(f.key) {
                *d += ds * k;
            }
            back(&self.w, g, KEY, &f.h, &t.query.map(|x| ds * x), &mut dh);
            back(&self.w, g, VALUE, &f.h, &dr.map(|x| a * x), &mut dh);
            let dz = std::array::from_fn(|j| dh[j] * (1. - f.h[j] * f.h[j]));
            for (d, z) in g[row(input[i])..].iter_mut().zip(dz) {
                *d += z;
            }
            let (layers, table) = g.split_at_mut(TABLE);
            for (lag, &prev) in input[..i].iter().rev().take(2).enumerate() {
                back(
                    &self.w,
                    layers,
                    lag * N,
                    self.embedding(prev),
                    &dz,
                    &mut table[prev * ROW..],
                );
            }
            dh = ZERO;
            if i > 0 {
                back(&self.w, layers, REC, &t.frames[i - 1].h, &dz, &mut dh);
            }
        }
        let (layers, table) = g.split_at_mut(TABLE);
        let id = *input.last().unwrap();
        back(
            &self.w,
            layers,
            QUERY,
            self.embedding(id),
            &dq,
            &mut table[id * ROW..],
        );
    }
    pub fn train(&mut self, data: &[(Vec<usize>, usize)], rng: &mut Random, updates: usize) {
        const BATCH: usize = 8;
        let mut g = vec![0.; self.size()];
        for _ in 0..updates {
            g.fill(0.);
            for _ in 0..BATCH {
                let (input, y) = &data[rng.index(data.len())];
                self.accumulate(input, *y, &mut g);
            }
            let scale = 1. / dot(&g, &g).sqrt().max(BATCH as f32);
            self.steps += 1;
            let t = self.steps.min(100000) as i32;
            let lr = 0.006 / (1. - 0.9f32.powi(t));
            let correction = 1. / (1. - 0.999f32.powi(t));
            for (i, grad) in g.iter().enumerate() {
                let d = grad * scale;
                self.m[i] = 0.9 * self.m[i] + 0.1 * d;
                self.v[i] = 0.999 * self.v[i] + 0.001 * d * d;
                self.w[i] -= lr * self.m[i] / ((self.v[i] * correction).sqrt() + 1e-8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_difference_for_each_parameter_group() {
        let mut rng = Random(103);
        let mut net = Net::new(&mut rng);
        net.expand(5, &mut rng);
        let x = [0, 3, 2, 1, 3, 0];
        let mut g = vec![0.; net.size()];
        net.accumulate(&x, 4, &mut g);
        let mut groups: Vec<Vec<_>> = (0..6).map(|i| (i * N..(i + 1) * N).collect()).collect();
        for offsets in [0..D, D..2 * D, 2 * D..3 * D, 3 * D..ROW] {
            groups.push(
                (0..5)
                    .flat_map(|i| offsets.clone().map(move |k| row(i) + k))
                    .collect(),
            );
        }
        for mut indices in groups {
            indices.sort_by(|&i, &j| g[j].abs().total_cmp(&g[i].abs()));
            assert!(g[indices[0]].abs() > 0.0001);
            for &i in indices.iter().take(6) {
                let old = net.w[i];
                let eps = 0.003;
                net.w[i] = old + eps;
                let plus = net.score(&x, 4, false).2;
                net.w[i] = old - eps;
                let minus = net.score(&x, 4, false).2;
                net.w[i] = old;
                let numeric = (plus - minus) / (2. * eps);
                assert!(
                    (g[i] - numeric).abs() < 0.00015 + 0.006 * numeric.abs(),
                    "parameter {i}: {} vs {numeric}",
                    g[i]
                );
            }
        }
    }
}
