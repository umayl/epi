use epi::{patterns::CostRouter, Epi, PD0Scratch};
use std::time::Instant;

const TICKS: usize = 96;
const TOOLS: [u64; 3] = [11, 23, 47];

fn cost(tool: u64, tick: usize) -> f64 {
    let phase = tick / 24;
    match (tool, phase) {
        (11, 0 | 1) => 1.0,
        (11, _) => 6.0,
        (23, 2 | 3) => 1.5,
        (23, _) => 3.0,
        (47, 1) => 0.5,
        (47, _) => 4.0,
        _ => unreachable!("tool list and cost table agree"),
    }
}

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub total_cost: f64,
    pub bytes: usize,
    pub elapsed: f64,
}

pub fn composed() -> Trial {
    let mut router = CostRouter::new(2).unwrap();
    let mut scratch = PD0Scratch::default();
    let mut total_cost = 0.0;
    let start = Instant::now();
    for tick in 0..TICKS {
        let context = [(tick % 24) as f64, (tick / 24) as f64];
        router.observe(&context, &mut scratch).unwrap();
        let tool = router.choose(&TOOLS).unwrap();
        let realized = cost(tool, tick);
        router.record_cost(tool, realized, &mut scratch).unwrap();
        total_cost += realized;
    }
    Trial {
        total_cost,
        bytes: router.allocated_memory_bytes() + scratch.allocated_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> Trial {
    let mut model = Epi::new(2).unwrap();
    let start = Instant::now();
    for tick in 0..TICKS {
        let context = [(tick % 24) as f64, (tick / 24) as f64];
        model.observe(&context).unwrap();
    }
    Trial {
        total_cost: 0.0,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let composed = composed();
    let flat = flat();
    println!(
        "cost-router total={} bytes={} time={:.6}s",
        composed.total_cost, composed.bytes, composed.elapsed
    );
    println!("flat Epi bytes={} time={:.6}s", flat.bytes, flat.elapsed);
}
