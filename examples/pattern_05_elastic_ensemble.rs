use epi::{patterns::ElasticEnsemble, Epi};
use std::time::Instant;

const TICKS: usize = 96;

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub reserve_ticks: usize,
    pub max_reserves: usize,
    pub bytes: usize,
    pub elapsed: f64,
}

pub fn run() -> Trial {
    let mut ensemble = ElasticEnsemble::new(3, 2).unwrap();
    let mut reserve_ticks = 0;
    let mut max_reserves = 0;
    let start = Instant::now();
    for tick in 0..TICKS {
        let inputs = [
            tick as f64,
            (tick % 8) as f64,
            if (32..48).contains(&tick) {
                (tick * 3) as f64
            } else {
                tick as f64
            },
        ];
        let reading = ensemble.observe(&inputs).unwrap();
        reserve_ticks += usize::from(reading.active_reserves != 0);
        max_reserves = max_reserves.max(reading.active_reserves);
    }
    Trial {
        reserve_ticks,
        max_reserves,
        bytes: ensemble.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> Trial {
    let mut model = Epi::new(3).unwrap();
    let start = Instant::now();
    for tick in 0..TICKS {
        let inputs = [
            tick as f64,
            (tick % 8) as f64,
            if (32..48).contains(&tick) {
                (tick * 3) as f64
            } else {
                tick as f64
            },
        ];
        model.observe(&inputs).unwrap();
    }
    Trial {
        reserve_ticks: 0,
        max_reserves: 0,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let trial = run();
    let flat = flat();
    println!(
        "elastic-ensemble reserve_ticks={} max_reserves={} bytes={} time={:.6}s",
        trial.reserve_ticks, trial.max_reserves, trial.bytes, trial.elapsed
    );
    println!("flat Epi bytes={} time={:.6}s", flat.bytes, flat.elapsed);
}
