use epi::{patterns::QuadrantTree, Epi};
use std::{mem::size_of, time::Instant};

const CALM: usize = 4;
const EPISODE: usize = 16;
const FAULTS: [&str; 3] = ["stuck", "drift", "hijack"];

struct Fault {
    kind: usize,
    cell: usize,
    tick: usize,
}

fn stream(width: usize, mut tick: impl FnMut(&[f64], Option<Fault>)) {
    let mut x = vec![0.0; width * width];
    for _ in 0..CALM {
        tick(&x, None);
    }
    let targets = [width + 1, 2 * width - 1, x.len() - width];
    for (kind, cell) in targets.into_iter().enumerate() {
        for t in 0..EPISODE {
            x.fill(16.0);
            x[cell] = match kind {
                0 => 0.0,
                1 => 16.0 + (t + 1) as f64,
                _ => {
                    if t % 2 == 0 {
                        -8.0
                    } else {
                        32.0
                    }
                }
            };
            tick(
                &x,
                Some(Fault {
                    kind,
                    cell,
                    tick: t + 1,
                }),
            );
        }
        x.fill(16.0);
        for _ in 0..CALM {
            tick(&x, None);
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub latency: [Option<usize>; 3],
    pub false_alarms: usize,
    pub collapses: usize,
    pub peak_bytes: usize,
    pub resting_bytes: usize,
}

pub fn run(width: usize) -> Trial {
    let mut tree = QuadrantTree::new(width).unwrap();
    let mut isolated = Vec::new();
    let mut latency = [None; 3];
    let mut false_alarms = 0;
    let mut collapses = 0;
    let mut peak_bytes = 0;
    stream(width, |x, fault| {
        let zooming = tree.active_branches() != 0;
        tree.scan(x, &mut isolated).unwrap();
        peak_bytes = peak_bytes
            .max(tree.allocated_memory_bytes() + isolated.capacity() * size_of::<usize>());
        collapses += usize::from(zooming && tree.active_branches() == 0);
        for &cell in &isolated {
            match &fault {
                Some(f) if cell == f.cell => {
                    latency[f.kind].get_or_insert(f.tick);
                }
                _ => false_alarms += 1,
            }
        }
    });
    Trial {
        latency,
        false_alarms,
        collapses,
        peak_bytes,
        resting_bytes: tree.allocated_memory_bytes() + isolated.capacity() * size_of::<usize>(),
    }
}

fn flat_bytes(width: usize) -> usize {
    let mut flat = Epi::new(width * width).unwrap();
    let mut peak = 0;
    stream(width, |x, _| {
        flat.observe(x).unwrap();
        peak = peak.max(flat.allocated_memory_bytes());
    });
    peak
}

#[allow(dead_code)]
fn main() {
    for width in [8, 16] {
        let n = width * width;
        let start = Instant::now();
        let trial = run(width);
        let elapsed = start.elapsed();
        let flat_start = Instant::now();
        let flat = flat_bytes(width);
        let flat_elapsed = flat_start.elapsed();
        println!("N={n} first isolation (ticks):");
        for (fault, delay) in FAULTS.iter().zip(trial.latency) {
            println!(
                "  {fault}: {}",
                delay.map_or("missed".into(), |ticks| ticks.to_string())
            );
        }
        println!(
            "false alarms={} collapses={} (calm window={CALM})",
            trial.false_alarms, trial.collapses
        );
        println!(
            "allocated_memory_bytes: tree peak={} resting={} flat peak={flat}",
            trial.peak_bytes, trial.resting_bytes
        );
        eprintln!(
            "pattern_01_quadrants N={n}: tree {:.6}s flat {:.6}s",
            elapsed.as_secs_f64(),
            flat_elapsed.as_secs_f64()
        );
        assert!(trial.latency.iter().all(Option::is_some));
        assert_eq!(trial.false_alarms, 0);
        assert_eq!(trial.collapses, FAULTS.len());
        assert!(trial.peak_bytes < flat);
    }
}
