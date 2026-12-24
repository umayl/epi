#[path = "common/mod.rs"]
pub(crate) mod common;

use common::*;
use epi::Epi;
use std::{fmt::Write, io};

const NAME: &str = "03_oracle_router";
const N: usize = 5;
const KEYS: [u64; N] = [0, 1, 2, 3, 4];
const METHODS: [&str; 8] = [
    "risk on",
    "value only",
    "FTL",
    "EWMA .25",
    "EWMA .65",
    "last error",
    "uniform random",
    "best fixed (reference)",
];
// Separate level, target noise, oracle assignment, burst, random policy, and per-oracle noise.
const LEVEL: u64 = 1;
const TARGET: u64 = 2;
const ASSIGNMENT: u64 = 3;
const BURSTS: u64 = 4;
const RANDOM: u64 = 5;
const ORACLE_NOISE: u64 = 6;

#[derive(Clone, Copy)]
struct Labels {
    trap: usize,
    good: usize,
    burst: bool,
}

struct Environment {
    levels: SplitMix64,
    target: SplitMix64,
    bursts: SplitMix64,
    noise: [SplitMix64; N],
    level: f64,
    trap: usize,
    good: [usize; 3],
    remaining: usize,
}

impl Environment {
    fn new(seed: u64) -> Self {
        let mut levels = SplitMix64::stream(seed, LEVEL);
        let order = SplitMix64::stream(seed, ASSIGNMENT).sample_k(N, 4);
        Self {
            level: level(&mut levels),
            levels,
            target: SplitMix64::stream(seed, TARGET),
            bursts: SplitMix64::stream(seed, BURSTS),
            noise: std::array::from_fn(|i| SplitMix64::stream(seed, ORACLE_NOISE + i as u64)),
            trap: order[0],
            good: [order[1], order[2], order[3]],
            remaining: 0,
        }
    }

    fn step(&mut self, t: usize, segment: usize) -> ([f64; N], Labels) {
        if t > 0 {
            change_level(&mut self.levels, &mut self.level);
        }
        let target = self.level + self.target.normal(0.0, 10.0);
        if self.remaining == 0 && self.bursts.uniform01() < 0.02 {
            self.remaining = 8;
        }
        let labels = Labels {
            trap: self.trap,
            good: self.good[segment],
            burst: self.remaining > 0,
        };
        if labels.burst {
            self.remaining -= 1;
        }
        let loss = std::array::from_fn(|k| {
            let (bias, sd) = if k == labels.trap {
                (if labels.burst { 80.0 } else { 0.0 }, 2.0)
            } else if k == labels.good {
                (0.0, 5.0)
            } else {
                (0.0, 20.0)
            };
            let forecast = target + self.noise[k].normal(bias, sd);
            (forecast - target).abs()
        });
        (loss, labels)
    }
}

fn argmin(xs: &[f64; N]) -> usize {
    (0..N)
        .min_by(|&i, &j| xs[i].total_cmp(&xs[j]).then_with(|| i.cmp(&j)))
        .unwrap()
}

struct Policies {
    epi: [Epi; 2],
    total: [f64; N],
    ewma: [[f64; N]; 2],
    last: Option<[f64; N]>,
    random: SplitMix64,
}

impl Policies {
    fn new(cfg: &RunCfg, seed: u64) -> Self {
        Self {
            epi: [true, false].map(|risk| cfg.epi(0, false, risk)),
            total: [0.0; N],
            ewma: [[0.0; N]; 2],
            last: None,
            random: SplitMix64::stream(seed, RANDOM),
        }
    }

    fn pick(&mut self) -> [usize; 7] {
        [
            self.epi[0].choose(&KEYS).unwrap() as usize,
            self.epi[1].choose(&KEYS).unwrap() as usize,
            argmin(&self.total),
            argmin(&self.ewma[0]),
            argmin(&self.ewma[1]),
            self.last.as_ref().map_or(0, argmin),
            self.random.below(N),
        ]
    }

    fn update(&mut self, loss: [f64; N]) {
        for (k, error) in loss.into_iter().enumerate() {
            for epi in &mut self.epi {
                epi.record_outcome(KEYS[k], -error).unwrap();
            }
            self.total[k] += error;
            for (avg, alpha) in self.ewma.iter_mut().zip([0.25, 0.65]) {
                avg[k] = if self.last.is_some() {
                    alpha * error + (1.0 - alpha) * avg[k]
                } else {
                    error
                };
            }
        }
        self.last = Some(loss);
    }
}

struct Trace {
    loss: [f64; N],
    picks: [usize; 7],
}

#[derive(Clone, Copy, Default)]
struct Score {
    error: f64,
    burst_routings: f64,
    good_fraction: f64,
    nonburst_trap_fraction: f64,
}

fn score(trace: &[Trace], labels: &[Labels]) -> [Score; 8] {
    let mut total = [0.0; N];
    for step in trace {
        for (sum, error) in total.iter_mut().zip(step.loss) {
            *sum += error;
        }
    }
    let best = argmin(&total);
    let mut scores = [Score::default(); 8];
    let mut nonburst = 0;
    for (step, label) in trace.iter().zip(labels) {
        nonburst += usize::from(!label.burst);
        for (score, pick) in scores.iter_mut().zip(step.picks.into_iter().chain([best])) {
            score.error += step.loss[pick];
            score.good_fraction += f64::from(pick == label.good);
            score.burst_routings += f64::from(pick == label.trap && label.burst);
            score.nonburst_trap_fraction += f64::from(pick == label.trap && !label.burst);
        }
    }
    assert!(nonburst > 0);
    for score in &mut scores {
        score.error /= trace.len() as f64;
        score.good_fraction /= trace.len() as f64;
        score.nonburst_trap_fraction /= nonburst as f64;
    }
    scores
}

pub fn run(cfg: &RunCfg) -> String {
    let steps = if cfg.reduced() { 120 } else { 600 };
    let mut fp = Fingerprint::new();
    let mut scores = Vec::new();
    for seed in cfg.seeds.clone() {
        fp.key(seed);
        let mut env = Environment::new(seed);
        let mut policies = Policies::new(cfg, seed);
        let mut trace = Vec::new();
        let mut labels = Vec::new();
        for t in 0..steps {
            let picks = policies.pick();
            for pick in picks {
                fp.key(KEYS[pick]);
            }
            let (loss, label) = env.step(t, t / (steps / 3));
            policies.update(loss);
            trace.push(Trace { loss, picks });
            labels.push(label);
        }
        record_seed_bytes(policies.epi.iter().map(Epi::allocated_memory_bytes).sum());
        if cfg.scramble_truth {
            labels.rotate_left(steps / 3);
            for label in &mut labels {
                label.trap = (label.trap + 1) % N;
                label.good = (label.good + 1) % N;
            }
        }
        scores.push(score(&trace, &labels));
    }
    let mut out = header(NAME);
    hypothesis(
        &mut out,
        "H3.1",
        "burst routings (value only - risk on)",
        &series(&scores, |s| s[1].burst_routings - s[0].burst_routings),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H3.2",
        "absolute error (FTL - risk on)",
        &series(&scores, |s| s[2].error - s[0].error),
        Hypothesis::Positive,
    );
    for (i, method) in METHODS.iter().enumerate() {
        writeln!(out, "{method}:").unwrap();
        metric(
            &mut out,
            "  mean absolute error",
            &series(&scores, |s| s[i].error),
        );
        metric(
            &mut out,
            "  trap-burst routings",
            &series(&scores, |s| s[i].burst_routings),
        );
        metric(
            &mut out,
            "  good oracle fraction",
            &series(&scores, |s| s[i].good_fraction),
        );
        metric(
            &mut out,
            "  trap fraction outside bursts",
            &series(&scores, |s| s[i].nonburst_trap_fraction),
        );
    }
    fp.report(&mut out);
    out
}

#[allow(dead_code)]
fn main() -> io::Result<()> {
    cli(NAME, 100..150, run)
}
