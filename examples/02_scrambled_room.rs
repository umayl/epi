#[path = "common/mod.rs"]
pub(crate) mod common;

use common::*;
use std::io;

const NAME: &str = "02_scrambled_room";
const N: usize = 16;
const TOP: usize = 24;
// Independent light-motion, noise and permutation streams.
const LIGHT: u64 = 1;
const NOISE: u64 = 2;
const PERMUTATION: u64 = 3;

fn distance_sq(i: usize, j: usize) -> usize {
    let dy = (i / 4).abs_diff(j / 4);
    let dx = (i % 4).abs_diff(j % 4);
    dy * dy + dx * dx
}

struct Environment {
    motion: SplitMix64,
    noise: SplitMix64,
    position: usize,
    permutation: Vec<usize>,
}

impl Environment {
    fn new(seed: u64) -> Self {
        let mut motion = SplitMix64::stream(seed, LIGHT);
        Self {
            position: motion.below(N),
            motion,
            noise: SplitMix64::stream(seed, NOISE),
            permutation: SplitMix64::stream(seed, PERMUTATION).sample_k(N, N),
        }
    }

    fn step(&mut self, t: usize) -> [f64; N] {
        if t > 0 {
            let options: Vec<_> = (0..N)
                .filter(|&i| distance_sq(i, self.position) == 1)
                .collect();
            self.position = options[self.motion.below(options.len())];
        }
        std::array::from_fn(|i| {
            let d2 = distance_sq(self.position, self.permutation[i]) as f64;
            100.0 * (-d2 / 2.0).exp() + self.noise.normal(0.0, 5.0)
        })
    }
}

type Pair = (usize, usize);

fn score_order(scores: Vec<(Pair, f64)>) -> Vec<Pair> {
    let mut scores = scores;
    scores.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scores.into_iter().map(|(pair, _)| pair).collect()
}

fn baselines(trace: &[[f64; N]]) -> [Vec<Pair>; 2] {
    let mut lo = trace[0];
    let mut hi = trace[0];
    let mut gap = [[0.0; N]; N];
    for x in trace {
        let u: [f64; N] = std::array::from_fn(|i| {
            lo[i] = lo[i].min(x[i]);
            hi[i] = hi[i].max(x[i]);
            if hi[i] > lo[i] {
                (x[i] - lo[i]) / (hi[i] - lo[i])
            } else {
                0.5
            }
        });
        for (i, j) in pairs(N) {
            gap[i][j] += (u[i] - u[j]).abs();
        }
    }
    let mut pearson = Vec::new();
    let mut plain_gap = Vec::new();
    let avg: [f64; N] = std::array::from_fn(|i| mean(&series(trace, |x| x[i])));
    for (i, j) in pairs(N) {
        let (xy, xx, yy) = trace.iter().fold((0.0, 0.0, 0.0), |(xy, xx, yy), x| {
            let (a, b) = (x[i] - avg[i], x[j] - avg[j]);
            (xy + a * b, xx + a * a, yy + b * b)
        });
        assert!(xx > 0.0 && yy > 0.0);
        pearson.push(((i, j), -xy / (xx * yy).sqrt()));
        plain_gap.push(((i, j), gap[i][j] / trace.len() as f64));
    }
    [score_order(pearson), score_order(plain_gap)]
}

fn score(ranking: &[Pair], truth: &[Pair]) -> [f64; 2] {
    let precision = ranking
        .iter()
        .take(TOP)
        .filter(|p| truth.contains(p))
        .count();
    let top = (0..N)
        .filter(|&k| {
            let p = ranking.iter().find(|&&(i, j)| i == k || j == k).unwrap();
            truth.contains(p)
        })
        .count();
    [precision as f64 / TOP as f64, top as f64 / N as f64]
}

pub fn run(cfg: &RunCfg) -> String {
    let steps = if cfg.reduced() { 150 } else { 1000 };
    let mut fp = Fingerprint::new();
    let mut scores = Vec::new();
    for seed in cfg.seeds.clone() {
        fp.key(seed);
        let mut env = Environment::new(seed);
        let mut epi = cfg.epi(N, true, false);
        let mut trace = Vec::new();
        for t in 0..steps {
            let x = env.step(t);
            fp.observation(&epi.observe(&x).unwrap());
            trace.push(x);
        }
        record_seed_bytes(epi.allocated_memory_bytes());
        let bindings = epi.bindings();
        fp.bindings(&bindings);
        let ranking: Vec<_> = bindings.into_iter().map(|b| (b.i, b.j)).collect();
        let baselines = baselines(&trace);
        let mut permutation = env.permutation;
        if cfg.scramble_truth {
            permutation.rotate_left(1);
        }
        let truth: Vec<_> = pairs(N)
            .filter(|&(i, j)| distance_sq(permutation[i], permutation[j]) == 1)
            .collect();
        assert_eq!(truth.len(), TOP);
        scores.push([
            score(&ranking, &truth),
            score(&baselines[0], &truth),
            score(&baselines[1], &truth),
        ]);
    }
    let mut out = header(NAME);
    hypothesis(
        &mut out,
        "H2.1",
        "precision@24 (epi - chance)",
        &series(&scores, |s| s[0][0] - 0.2),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H2.2",
        "precision@24 (epi - Pearson)",
        &series(&scores, |s| s[0][0] - s[1][0]),
        Hypothesis::Descriptive,
    );
    for (i, method) in ["epi", "Pearson", "plain mean gap"].into_iter().enumerate() {
        metric(
            &mut out,
            &format!("{method} precision@24"),
            &series(&scores, |s| s[i][0]),
        );
        metric(
            &mut out,
            &format!("{method} top-1 neighbor"),
            &series(&scores, |s| s[i][1]),
        );
    }
    out.push_str("chance: precision@24=0.200000 top-1=0.200000\n");
    fp.report(&mut out);
    out
}

#[allow(dead_code)]
fn main() -> io::Result<()> {
    cli(NAME, 100..150, run)
}
