use epi::{
    patterns::{RelationTracker, SignalBus},
    Epi, PD0Scratch,
};
use std::time::Instant;

const CHANNELS: usize = 12;
const TICKS: usize = 64;

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub relations: usize,
    pub active_relations: usize,
    pub backward_deltas: usize,
    pub bytes: usize,
    pub elapsed: f64,
}

pub fn composed() -> Trial {
    let mut relations = RelationTracker::new(CHANNELS).unwrap();
    let mut scratch = PD0Scratch::default();
    let start = Instant::now();
    for tick in 0..TICKS {
        let values: [f64; CHANNELS] = std::array::from_fn(|index| {
            let shift = if index >= CHANNELS / 2 && tick >= TICKS / 2 {
                16.0
            } else {
                0.0
            };
            (index + tick % 5) as f64 + shift
        });
        relations
            .observe(SignalBus::new(&values), &mut scratch)
            .unwrap();
    }
    Trial {
        relations: relations.bindings().len(),
        active_relations: relations.active_relation_count(),
        backward_deltas: relations.backward_deltas().len(),
        bytes: relations.allocated_memory_bytes() + scratch.allocated_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> Trial {
    let mut model = Epi::new(CHANNELS).unwrap();
    let start = Instant::now();
    for tick in 0..TICKS {
        let values: [f64; CHANNELS] = std::array::from_fn(|index| {
            let shift = if index >= CHANNELS / 2 && tick >= TICKS / 2 {
                16.0
            } else {
                0.0
            };
            (index + tick % 5) as f64 + shift
        });
        model.observe(&values).unwrap();
    }
    Trial {
        relations: 0,
        active_relations: 0,
        backward_deltas: 0,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let composed = composed();
    let flat = flat();
    println!(
        "relations={} active={} backward_deltas={} bytes={} time={:.6}s",
        composed.relations,
        composed.active_relations,
        composed.backward_deltas,
        composed.bytes,
        composed.elapsed
    );
    println!("flat Epi bytes={} time={:.6}s", flat.bytes, flat.elapsed);
}
