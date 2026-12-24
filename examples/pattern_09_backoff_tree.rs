use epi::{patterns::BackoffTree, Epi};
use std::time::Instant;

const FAMILIES: u64 = 4;
const GROUPS: u64 = 4;
const LEAVES: u64 = 64;
const ROUNDS: usize = 64;
const TRIES: usize = 48;

type Path = [u64; 3];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1_u64 << 31) as f64
    }
}

/// A leaf's success probability is set by its group, with a small leaf-level offset.
fn chance(path: Path) -> f64 {
    let base = if (path[0] + path[1]) % 3 == 0 {
        0.8
    } else {
        0.1
    };
    (base + (path[2] % 5) as f64 * 0.02 - 0.04).clamp(0.0, 1.0)
}

fn path(index: u64) -> Path {
    [
        index / (GROUPS * LEAVES),
        index / LEAVES % GROUPS,
        index % LEAVES,
    ]
}

fn all_paths() -> impl Iterator<Item = Path> {
    (0..FAMILIES * GROUPS * LEAVES).map(path)
}

/// Batches of outcomes, the same for both trials. Most leaves are tried only a few times.
fn stream() -> Vec<Vec<(Path, bool)>> {
    let mut rng = Lcg(7);
    (0..ROUNDS)
        .map(|_| {
            (0..TRIES)
                .map(|_| {
                    let path = path(rng.next() % (FAMILIES * GROUPS * LEAVES));
                    (path, rng.unit() < chance(path))
                })
                .collect()
        })
        .collect()
}

#[derive(Debug, PartialEq)]
pub struct Trial {
    /// Mean |estimate - true chance| over every leaf.
    pub error: f64,
    /// The same over leaves tried at most once.
    pub cold_error: f64,
    pub cold_leaves: usize,
    pub directories: usize,
    pub watchers: usize,
    pub bytes: usize,
    pub elapsed: f64,
}

fn errors(estimate: impl Fn(Path) -> f64, trials: impl Fn(Path) -> u32) -> (f64, f64, usize) {
    let (mut total, mut cold, mut cold_leaves, mut leaves) = (0.0, 0.0, 0, 0);
    for path in all_paths() {
        let error = (estimate(path) - chance(path)).abs();
        total += error;
        leaves += 1;
        if trials(path) <= 1 {
            cold += error;
            cold_leaves += 1;
        }
    }
    (
        total / leaves as f64,
        cold / cold_leaves.max(1) as f64,
        cold_leaves,
    )
}

pub fn composed() -> Trial {
    let batches = stream();
    let start = Instant::now();
    let mut tree = BackoffTree::new(2).unwrap();
    for batch in &batches {
        let outcomes: Vec<(&[u64], bool)> = batch
            .iter()
            .map(|(path, success)| (path.as_slice(), *success))
            .collect();
        tree.record(&outcomes).unwrap();
    }
    let (error, cold_error, cold_leaves) = errors(
        |path| tree.estimate(&path).unwrap(),
        |path| tree.tally(&path).unwrap().trials,
    );
    Trial {
        error,
        cold_error,
        cold_leaves,
        directories: tree.directories(),
        watchers: tree.watchers(),
        bytes: tree.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

/// One Epi key per leaf, falling back to the overall success rate for a leaf never tried.
pub fn flat() -> Trial {
    let batches = stream();
    let start = Instant::now();
    let mut model = Epi::new(1).unwrap();
    let key = |path: Path| (path[0] * GROUPS + path[1]) * LEAVES + path[2];
    let (mut trials, mut successes) = (0_u32, 0_u32);
    for batch in &batches {
        for &(path, success) in batch {
            model
                .record_outcome(key(path), f64::from(u8::from(success)))
                .unwrap();
            trials += 1;
            successes += u32::from(success);
        }
    }
    let overall = f64::from(successes) / f64::from(trials.max(1));
    let (error, cold_error, cold_leaves) = errors(
        |path| {
            model
                .value(key(path))
                .unwrap()
                .unwrap_or(overall)
                .clamp(0.0, 1.0)
        },
        |path| model.outcomes(key(path)) as u32,
    );
    Trial {
        error,
        cold_error,
        cold_leaves,
        directories: 0,
        watchers: 1,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let composed = composed();
    let flat = flat();
    println!(
        "backoff-tree error={:.4} cold_error={:.4} cold_leaves={} directories={} watchers={} bytes={} time={:.6}s",
        composed.error,
        composed.cold_error,
        composed.cold_leaves,
        composed.directories,
        composed.watchers,
        composed.bytes,
        composed.elapsed
    );
    println!(
        "flat Epi error={:.4} cold_error={:.4} cold_leaves={} bytes={} time={:.6}s",
        flat.error, flat.cold_error, flat.cold_leaves, flat.bytes, flat.elapsed
    );
}
