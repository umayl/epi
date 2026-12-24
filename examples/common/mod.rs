#![allow(dead_code)] // Each example crate uses a different subset.

use epi::{Binding, Epi, Observation};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(not(feature = "parallel"))]
use std::thread;
use std::{
    fmt::Write,
    io,
    ops::Range,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

pub const SIDE: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    Full,
    Reduced,
}

#[derive(Clone)]
pub struct RunCfg {
    pub seeds: Range<u64>,
    pub scale: Scale,
    pub scramble_truth: bool,
}

impl RunCfg {
    pub fn reduced(&self) -> bool {
        self.scale == Scale::Reduced
    }

    #[cfg(feature = "ablation")]
    pub fn epi(&self, channels: usize, bind: bool, risk: bool) -> Epi {
        let model = Epi::with_ablation(channels, SIDE, bind, risk, self.reduced()).unwrap();
        #[cfg(feature = "parallel")]
        let model =
            model.with_probe_parallelism(self.seeds.end - self.seeds.start < workers() as u64);
        model
    }
}

pub struct SplitMix64 {
    state: u64,
    cached: Option<f64>,
}

impl SplitMix64 {
    pub fn stream(seed: u64, stream_id: u64) -> Self {
        Self {
            state: seed.wrapping_mul(1_000_003) ^ stream_id,
            cached: None,
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn uniform01(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
    }

    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        let n = n as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let product = u128::from(self.next()) * u128::from(n);
            if product as u64 >= threshold {
                return (product >> 64) as usize;
            }
        }
    }

    pub fn normal(&mut self, mu: f64, sd: f64) -> f64 {
        if let Some(z) = self.cached.take() {
            return mu + sd * z;
        }
        let u1 = 1.0 - self.uniform01();
        let u2 = self.uniform01();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.cached = Some(radius * angle.sin());
        mu + sd * (radius * angle.cos())
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }

    pub fn sample_k(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n);
        let mut values: Vec<_> = (0..n).collect();
        self.shuffle(&mut values);
        values.truncate(k);
        values
    }
}

pub fn level(rng: &mut SplitMix64) -> f64 {
    30.0 + 200.0 * rng.uniform01()
}

pub fn change_level(rng: &mut SplitMix64, level_now: &mut f64) {
    if rng.uniform01() < 0.05 {
        *level_now = level(rng);
    }
}

pub fn mean(xs: &[f64]) -> f64 {
    assert!(!xs.is_empty());
    xs.iter().fold(0.0, |sum, x| sum + x) / xs.len() as f64
}

pub fn stdev(xs: &[f64], avg: f64) -> f64 {
    assert!(xs.len() > 1);
    (xs.iter().fold(0.0, |sum, &x| sum + (x - avg) * (x - avg)) / (xs.len() - 1) as f64).sqrt()
}

pub fn median(xs: &[f64]) -> f64 {
    assert!(!xs.is_empty());
    let mut xs = xs.to_vec();
    xs.sort_by(f64::total_cmp);
    let m = xs.len() / 2;
    if xs.len() % 2 == 0 {
        (xs[m - 1] + xs[m]) / 2.0
    } else {
        xs[m]
    }
}

fn interval(xs: &[f64]) -> (f64, f64, f64) {
    let avg = mean(xs);
    let t = match xs.len() {
        2 => 12.706205,
        20 => 2.093024,
        50 => 2.009575,
        n => panic!("no registered confidence interval for {n} seeds"),
    };
    let margin = t * stdev(xs, avg) / (xs.len() as f64).sqrt();
    (avg, avg - margin, avg + margin)
}

pub fn exact_binomial_upper(hits: usize, n: usize, p: f64) -> f64 {
    let mut term = (1.0 - p).powi(n as i32);
    let mut tail = 0.0;
    for k in 0..=n {
        if k >= hits {
            tail += term;
        }
        term *= ((n - k) as f64 / (k + 1) as f64) * (p / (1.0 - p));
    }
    tail.min(1.0)
}

pub fn metric(out: &mut String, name: &str, xs: &[f64]) {
    let (avg, low, high) = interval(xs);
    writeln!(out, "{name:<34} mean={avg:.6} 95% CI [{low:.6}, {high:.6}]").unwrap();
}

pub fn hypothesis(out: &mut String, id: &str, name: &str, xs: &[f64], test: Hypothesis) {
    let (avg, low, high) = interval(xs);
    let wins = xs.iter().filter(|&&x| x > 0.0).count();
    let (verdict, p) = match test {
        Hypothesis::Positive => (
            if low > 0.0 {
                "SUPPORTED"
            } else {
                "NOT SUPPORTED"
            },
            None,
        ),
        Hypothesis::Descriptive => ("DESCRIPTIVE (no directional claim)", None),
        Hypothesis::Binomial(chance) => {
            let p = exact_binomial_upper(wins, xs.len(), chance);
            (
                if p < 0.05 {
                    "SUPPORTED"
                } else {
                    "NOT SUPPORTED"
                },
                Some(p),
            )
        }
    };
    write!(
        out,
        "{id} {verdict}: {name} mean={avg:.6} 95% CI [{low:.6}, {high:.6}] wins={wins}/{}",
        xs.len()
    )
    .unwrap();
    if let Some(p) = p {
        write!(out, " exact upper-tail p={p:.9}").unwrap();
    }
    out.push('\n');
}

pub enum Hypothesis {
    Positive,
    Descriptive,
    Binomial(f64),
}

pub fn series<R>(rows: &[R], get: impl Fn(&R) -> f64) -> Vec<f64> {
    rows.iter().map(get).collect()
}

pub fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}

pub struct Fingerprint {
    hash: u64,
    recorded: Option<Vec<u8>>,
}

impl Fingerprint {
    pub fn new() -> Self {
        Self {
            hash: 0xcbf29ce484222325,
            recorded: None,
        }
    }

    pub fn recorder() -> Self {
        Self {
            recorded: Some(Vec::new()),
            ..Self::new()
        }
    }

    pub fn replay(&mut self, recorder: Self) {
        self.bytes(&recorder.recorded.expect("a decision recorder"));
    }

    fn bytes(&mut self, bytes: &[u8]) {
        if let Some(recorded) = &mut self.recorded {
            recorded.extend_from_slice(bytes);
            return;
        }
        for &byte in bytes {
            self.hash ^= u64::from(byte);
            self.hash = self.hash.wrapping_mul(0x100000001b3);
        }
    }

    pub fn key(&mut self, key: u64) {
        self.bytes(&key.to_le_bytes());
    }

    pub fn observation(&mut self, observation: &Observation) {
        self.key(observation.trusted.len() as u64);
        for &trusted in &observation.trusted {
            self.bytes(&[u8::from(trusted)]);
        }
        match observation.world_forecast {
            Some(value) => {
                self.bytes(&[1]);
                self.key(value.to_bits());
            }
            None => self.bytes(&[0]),
        }
    }

    pub fn bindings(&mut self, bindings: &[Binding]) {
        self.key(bindings.len() as u64);
        for b in bindings {
            self.key(b.i as u64);
            self.key(b.j as u64);
        }
    }

    pub fn report(&self, out: &mut String) {
        writeln!(out, "decisions fp=0x{:016x}", self.hash).unwrap();
    }
}

pub fn workers() -> usize {
    #[cfg(feature = "parallel")]
    return rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    thread::available_parallelism().map_or(1, |count| count.get())
}

/// Workers pull seeds from a shared counter and record decisions privately.
/// Folding in seed order preserves the serial report and fingerprint.
pub fn par_seeds<T: Send>(
    seeds: Range<u64>,
    workers: usize,
    fp: &mut Fingerprint,
    eval: impl Fn(u64, &mut Fingerprint) -> T + Sync,
) -> Vec<T> {
    let count = (seeds.end - seeds.start) as usize;
    if workers <= 1 || count <= 1 {
        return seeds.map(|seed| eval(seed, fp)).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut out = Vec::new();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= count {
                return out;
            }
            let mut recorder = Fingerprint::recorder();
            let value = eval(seeds.start + k as u64, &mut recorder);
            out.push((k, value, recorder));
        }
    };
    let jobs = 0..workers.min(count);
    // Nested probe jobs must share the seed workers, not start a second pool.
    #[cfg(feature = "parallel")]
    let mut done: Vec<_> = jobs.into_par_iter().flat_map_iter(|_| work()).collect();
    #[cfg(not(feature = "parallel"))]
    let mut done: Vec<_> = thread::scope(|scope| {
        let handles: Vec<_> = jobs.map(|_| scope.spawn(work)).collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("seed worker panicked"))
            .collect()
    });
    done.sort_unstable_by_key(|&(k, ..)| k);
    done.into_iter()
        .map(|(_, value, recorder)| {
            fp.replay(recorder);
            value
        })
        .collect()
}

pub fn header(example: &str) -> String {
    // Both versions identify the registered experiment, not the local build.
    const REFERENCE: &str = "epi 0.3.0 pd0 v0.3.0 b0bfac10b43013f47e407deaa6cc881910e6875b";
    format!("{example} {REFERENCE} side={SIDE}\n")
}

static MAX_SEED_BYTES: AtomicUsize = AtomicUsize::new(0);

pub fn record_seed_bytes(bytes: usize) {
    MAX_SEED_BYTES.fetch_max(bytes, Ordering::Relaxed);
}

pub fn cli(example: &str, seeds: Range<u64>, run: fn(&RunCfg) -> String) -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let verify = match args.as_slice() {
        [] => false,
        [arg] if arg == "--verify" => true,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected no arguments or --verify",
            ))
        }
    };
    let pd0 = include_str!("../../Cargo.lock")
        .split("[[package]]")
        .find(|block| block.lines().any(|line| line == "name = \"pd0\""))
        .and_then(|block| block.lines().find_map(|s| s.strip_prefix("version = ")))
        .expect("pd0 version in Cargo.lock");
    eprintln!(
        "running epi {} pd0 {pd0}; report header identifies the frozen reference",
        env!("CARGO_PKG_VERSION")
    );
    let start = Instant::now();
    let report = run(&RunCfg {
        seeds,
        scale: Scale::Full,
        scramble_truth: false,
    });
    print!("{report}");
    eprintln!(
        "{example}: {:.3}s; max end-of-seed allocated_memory_bytes={}",
        start.elapsed().as_secs_f64(),
        MAX_SEED_BYTES.load(Ordering::Relaxed)
    );
    if verify {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("results")
            .join(format!("{example}.txt"));
        if std::fs::read(&path)? != report.as_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("report differs from {}", path.display()),
            ));
        }
    }
    Ok(())
}
