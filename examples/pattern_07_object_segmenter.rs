use epi::{patterns::ObjectSegmenter, Epi};
use std::time::Instant;

const WIDTH: usize = 8;
const TICKS: usize = 32;

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub objects: usize,
    pub boundaries: usize,
    pub active_branches: usize,
    pub bytes: usize,
    pub elapsed: f64,
}

fn grid(tick: usize, values: &mut [f64]) {
    values.fill(0.0);
    for row in 1..4 {
        for column in 1..3 {
            values[row * WIDTH + column] = 2.0;
        }
    }
    for row in 4..7 {
        for column in 4..7 {
            values[row * WIDTH + column] = if tick < TICKS / 2 { 5.0 } else { 9.0 };
        }
    }
}

pub fn composed() -> Trial {
    let mut segmenter = ObjectSegmenter::new(WIDTH).unwrap();
    let mut values = vec![0.0; WIDTH * WIDTH];
    let start = Instant::now();
    let mut latest = None;
    for tick in 0..TICKS {
        grid(tick, &mut values);
        latest = Some(segmenter.observe(&values).unwrap());
    }
    let latest = latest.unwrap();
    Trial {
        objects: latest.objects.len(),
        boundaries: latest.boundaries.len(),
        active_branches: latest.reading.active_branches,
        bytes: segmenter.allocated_memory_bytes() + latest.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> Trial {
    let mut model = Epi::new(WIDTH * WIDTH).unwrap();
    let mut values = vec![0.0; WIDTH * WIDTH];
    let start = Instant::now();
    for tick in 0..TICKS {
        grid(tick, &mut values);
        model.observe(&values).unwrap();
    }
    Trial {
        objects: 0,
        boundaries: 0,
        active_branches: 0,
        bytes: model.allocated_memory_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let composed = composed();
    let flat = flat();
    println!(
        "objects={} boundaries={} active_branches={} bytes={} time={:.6}s",
        composed.objects,
        composed.boundaries,
        composed.active_branches,
        composed.bytes,
        composed.elapsed
    );
    println!("flat Epi bytes={} time={:.6}s", flat.bytes, flat.elapsed);
}
