use epi::{patterns::FastSlowCascade, Epi, PD0Scratch};
use std::time::Instant;

const TICKS: usize = 128;

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub slow_updates: usize,
    pub bytes: usize,
    pub elapsed: f64,
}

fn input(tick: usize) -> [f64; 2] {
    [
        tick.min(16) as f64,
        if (32..48).contains(&tick) {
            (tick * 2) as f64
        } else {
            1.0
        },
    ]
}

pub fn composed() -> Trial {
    let mut cascade = FastSlowCascade::new(2).unwrap();
    let mut scratch = PD0Scratch::default();
    let mut slow_updates = 0;
    let start = Instant::now();
    for tick in 0..TICKS {
        let input = input(tick);
        let reading = cascade
            .step(&input, (tick % 3) as u64, input[0] - input[1], &mut scratch)
            .unwrap();
        slow_updates += usize::from(reading.slow.is_some());
    }
    Trial {
        slow_updates,
        bytes: cascade.allocated_memory_bytes() + scratch.allocated_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> Trial {
    let mut model = Epi::new(2).unwrap();
    let start = Instant::now();
    for tick in 0..TICKS {
        let input = input(tick);
        model.observe(&input).unwrap();
    }
    Trial {
        slow_updates: 0,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let composed = composed();
    let flat = flat();
    println!(
        "fast-slow-cascade slow summaries={} bytes={} time={:.6}s",
        composed.slow_updates, composed.bytes, composed.elapsed
    );
    println!("flat Epi bytes={} time={:.6}s", flat.bytes, flat.elapsed);
}
