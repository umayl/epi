use epi::{patterns::KeyedPool, Epi, PD0Scratch};
use std::time::Instant;

const KEYS: [u64; 4] = [3, 17, 29, 61];
const TICKS: usize = 96;

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub members: usize,
    pub bytes: usize,
    pub elapsed: f64,
}

pub fn composed() -> Trial {
    let mut pool = KeyedPool::new();
    let mut scratch = PD0Scratch::default();
    let start = Instant::now();
    for tick in 0..TICKS {
        for (index, key) in KEYS.iter().copied().enumerate() {
            let value = (tick as f64 / (index + 1) as f64).sin();
            pool.observe(key, value, &mut scratch).unwrap();
        }
    }
    Trial {
        members: pool.len(),
        bytes: pool.allocated_memory_bytes() + scratch.allocated_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> Trial {
    let mut model = Epi::new(KEYS.len()).unwrap();
    let start = Instant::now();
    for tick in 0..TICKS {
        let values: Vec<_> = KEYS
            .iter()
            .enumerate()
            .map(|(index, _)| (tick as f64 / (index + 1) as f64).sin())
            .collect();
        model.observe(&values).unwrap();
    }
    Trial {
        members: 1,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let composed = composed();
    let flat = flat();
    println!(
        "keyed-pool count={} bytes={} time={:.6}s",
        composed.members, composed.bytes, composed.elapsed
    );
    println!("flat Epi bytes={} time={:.6}s", flat.bytes, flat.elapsed);
}
