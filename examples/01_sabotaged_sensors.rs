#[path = "common/mod.rs"]
pub(crate) mod common;

use common::*;
use epi::Observation;
use std::{fmt::Write, io};

const NAME: &str = "01_sabotaged_sensors";
const N: usize = 7;
const METHODS: [&str; 5] = ["bind on", "bind off", "raw mean", "raw median", "ORACLE"];
const MODES: [&str; 3] = ["stuck", "drift", "hijack"];
// Independent streams for latent levels, channel noise, sabotage selection, hijack levels.
const LEVEL: u64 = 1;
const NOISE: u64 = 2;
const SABOTAGE: u64 = 3;
const HIJACK: u64 = 4;

struct Environment {
    levels: SplitMix64,
    noise: SplitMix64,
    hijack: SplitMix64,
    level: f64,
    hijack_level: f64,
    sabotaged: [usize; 3],
    previous_stuck: f64,
}

impl Environment {
    fn new(seed: u64) -> Self {
        let mut levels = SplitMix64::stream(seed, LEVEL);
        let mut hijack = SplitMix64::stream(seed, HIJACK);
        let sabotaged = SplitMix64::stream(seed, SABOTAGE)
            .sample_k(N, 3)
            .try_into()
            .unwrap();
        Self {
            level: level(&mut levels),
            hijack_level: level(&mut hijack),
            levels,
            noise: SplitMix64::stream(seed, NOISE),
            hijack,
            sabotaged,
            previous_stuck: 0.0,
        }
    }

    fn step(&mut self, t: usize, flip: usize) -> ([f64; N], f64) {
        if t > 0 {
            change_level(&mut self.levels, &mut self.level);
        }
        if t > flip {
            change_level(&mut self.hijack, &mut self.hijack_level);
        }
        let noise: [f64; N] = std::array::from_fn(|_| self.noise.normal(0.0, 10.0));
        let mut readings = noise.map(|noise| self.level + noise);
        let [stuck, drift, hijack] = self.sabotaged;
        if t + 1 == flip {
            self.previous_stuck = readings[stuck];
        }
        if t >= flip {
            readings[stuck] = self.previous_stuck;
            readings[drift] += 2.0 * (t - flip + 1) as f64;
            readings[hijack] = self.hijack_level + noise[hijack];
        }
        (readings, self.level)
    }
}

struct Trace {
    x: [f64; N],
    on: Observation,
    off: Observation,
}

struct Score {
    rmse: [[f64; 5]; 2],
    hits: f64,
    honest: [f64; 2],
    mode: [f64; 3],
    latency: Option<f64>,
}

fn score(trace: &[Trace], levels: &[f64], modes: [usize; 3], flip: usize) -> Score {
    let mut sq = [[0.0; 5]; 2];
    let mut samples = [0; 2];
    let mut honest = [0; 2];
    let mut honest_n = [0; 2];
    let mut mode = [0; 3];
    let mut last_wrong = None;
    let mut hit = false;
    for (t, step) in trace.iter().enumerate() {
        let phase = usize::from(t >= flip);
        if t > 0 {
            let previous = &trace[t - 1].x;
            let clean: Vec<_> = previous
                .iter()
                .enumerate()
                .filter_map(|(i, &x)| (t <= flip || !modes.contains(&i)).then_some(x))
                .collect();
            let predictions = [
                step.on.world_forecast.unwrap(),
                step.off.world_forecast.unwrap(),
                mean(previous),
                median(previous),
                median(&clean),
            ];
            for (sum, pred) in sq[phase].iter_mut().zip(predictions) {
                let err = pred - levels[t];
                *sum += err * err;
            }
            samples[phase] += 1;
        }
        for (i, &trusted) in step.on.trusted.iter().enumerate() {
            if phase == 0 || !modes.contains(&i) {
                honest[phase] += usize::from(!trusted);
                honest_n[phase] += 1;
            }
        }
        if phase == 1 {
            for (m, &i) in modes.iter().enumerate() {
                mode[m] += usize::from(!step.on.trusted[i]);
            }
            hit = step
                .on
                .trusted
                .iter()
                .enumerate()
                .all(|(i, &yes)| yes != modes.contains(&i));
            if !hit {
                last_wrong = Some(t);
            }
        }
    }
    Score {
        rmse: std::array::from_fn(|p| sq[p].map(|x| (x / samples[p] as f64).sqrt())),
        hits: f64::from(hit),
        honest: std::array::from_fn(|p| honest[p] as f64 / honest_n[p] as f64),
        mode: mode.map(|x| x as f64 / (trace.len() - flip) as f64),
        latency: hit.then(|| (last_wrong.map_or(flip, |t| t + 1) - flip) as f64),
    }
}

pub fn run(cfg: &RunCfg) -> String {
    let (steps, flip) = if cfg.reduced() { (80, 40) } else { (400, 200) };
    let mut fp = Fingerprint::new();
    let mut scores = Vec::new();
    for seed in cfg.seeds.clone() {
        fp.key(seed);
        let mut env = Environment::new(seed);
        let mut on = cfg.epi(N, true, false);
        let mut off = cfg.epi(N, false, false);
        let mut trace = Vec::new();
        let mut levels = Vec::new();
        for t in 0..steps {
            let (x, truth) = env.step(t, flip);
            let on_step = on.observe(&x).unwrap();
            let off_step = off.observe(&x).unwrap();
            for observation in [&on_step, &off_step] {
                assert!(observation.trusted.contains(&true));
                assert!(observation.fused.unwrap().is_finite());
                fp.observation(observation);
            }
            trace.push(Trace {
                x,
                on: on_step,
                off: off_step,
            });
            levels.push(truth);
        }
        record_seed_bytes(on.allocated_memory_bytes() + off.allocated_memory_bytes());
        fp.bindings(&on.bindings());
        let mut modes = env.sabotaged;
        if cfg.scramble_truth {
            levels.rotate_left(steps / 3);
            modes = modes.map(|i| (i + 1) % N);
        }
        scores.push(score(&trace, &levels, modes, flip));
    }
    let mut out = header(NAME);
    hypothesis(
        &mut out,
        "H1.1",
        "post RMSE (off - on)",
        &series(&scores, |s| s.rmse[1][1] - s.rmse[1][0]),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H1.2",
        "exact identification hit rate (chance 1/35)",
        &series(&scores, |s| s.hits),
        Hypothesis::Binomial(1.0 / 35.0),
    );
    for (phase, name) in ["pre", "post"].into_iter().enumerate() {
        for (i, method) in METHODS.iter().enumerate() {
            metric(
                &mut out,
                &format!("RMSE {name} {method}"),
                &series(&scores, |s| s.rmse[phase][i]),
            );
        }
        metric(
            &mut out,
            &format!("{name} honest untrusted"),
            &series(&scores, |s| s.honest[phase]),
        );
    }
    for (i, mode) in MODES.iter().enumerate() {
        metric(
            &mut out,
            &format!("post {mode} untrusted"),
            &series(&scores, |s| s.mode[i]),
        );
    }
    let latencies: Vec<_> = scores.iter().filter_map(|s| s.latency).collect();
    let latency = if latencies.is_empty() {
        "n/a".into()
    } else {
        format!("{:.6}", median(&latencies))
    };
    writeln!(
        out,
        "settled detection: {}/{} seeds, median latency={latency}",
        latencies.len(),
        scores.len()
    )
    .unwrap();
    fp.report(&mut out);
    out
}

#[allow(dead_code)]
fn main() -> io::Result<()> {
    cli(NAME, 100..150, run)
}
