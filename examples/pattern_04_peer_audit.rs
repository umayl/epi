use epi::{
    patterns::{PeerAudit, SignalBus},
    Epi, PD0Scratch,
};
use std::time::Instant;

const PEERS: usize = 5;
pub const SUBJECT: usize = PEERS / 2;
const PAINKILLER: u64 = PEERS as u64;
const ONSET: usize = 32;
pub const EXPIRY: usize = ONSET + 32;
const END: usize = EXPIRY + 128;

#[derive(Default)]
struct SignalFrame {
    forecasts: [f64; PEERS],
}

struct Peer {
    model: Epi,
    tools: &'static [u64],
    offset: f64,
}

impl Peer {
    fn step(&mut self, world: f64, intervention: bool, scratch: &mut PD0Scratch) -> f64 {
        let key = if intervention && self.tools.contains(&PAINKILLER) {
            PAINKILLER
        } else {
            self.model.choose(&self.tools[..1]).unwrap()
        };
        let forecast = self.model.world_forecast().unwrap();
        let input = if key == PAINKILLER {
            forecast.expect("intervention follows warm-up")
        } else {
            world + self.offset
        };
        let observed = self.model.observe_with_scratch(&[input], scratch).unwrap();
        let miss = observed.world_forecast.map_or(0.0, |v| (input - v).abs());
        self.model
            .record_outcome_with_scratch(key, -miss, scratch)
            .unwrap();
        self.model.world_forecast().unwrap().unwrap()
    }
}

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub quarantine: Option<usize>,
    pub recovery: Option<usize>,
    pub distrusted_ticks: usize,
    pub final_trusted: bool,
    pub bytes: usize,
    pub elapsed: f64,
}

#[derive(Debug, PartialEq)]
pub struct FlatTrial {
    pub bytes: usize,
    pub elapsed: f64,
}

pub fn run(mut trace: impl FnMut(usize, &[f64], &Epi)) -> Trial {
    let start = Instant::now();
    const TOOLS: [&[u64]; PEERS] = [&[0], &[1], &[2, PAINKILLER], &[3], &[4]];
    let mut peers: [Peer; PEERS] = std::array::from_fn(|i| Peer {
        model: Epi::new(1).unwrap(),
        tools: TOOLS[i],
        offset: i as f64 - SUBJECT as f64,
    });
    let mut bus = SignalFrame::default();
    let mut audit = PeerAudit::new(PEERS).unwrap();
    let mut scratch = PD0Scratch::default();
    let mut quarantine = None;
    let mut recovery = None;
    let mut distrusted_ticks = 0;
    for t in 0..END {
        let world = if t < ONSET { 0.0 } else { 16.0 };
        let active = (ONSET..EXPIRY).contains(&t);
        for (slot, peer) in bus.forecasts.iter_mut().zip(&mut peers) {
            *slot = peer.step(world, active, &mut scratch);
        }
        // Only the contiguous forecast slice crosses the audit boundary.
        let trusted = audit
            .observe(SignalBus::new(&bus.forecasts), &mut scratch)
            .unwrap()
            .trusted[SUBJECT];
        trace(t, &bus.forecasts, audit.audit());
        if t + 1 == ONSET {
            assert!(trusted, "peer must be trusted before intervention");
        }
        if active && !trusted {
            quarantine.get_or_insert(t - ONSET + 1);
            distrusted_ticks += 1;
        }
        if t >= EXPIRY {
            if trusted {
                recovery.get_or_insert(t - EXPIRY + 1);
            } else {
                recovery = None;
            }
        }
    }
    let subject = &peers[SUBJECT].model;
    assert_eq!(subject.outcomes(PAINKILLER), (EXPIRY - ONSET) as u64);
    assert_eq!(subject.value(PAINKILLER).unwrap(), Some(0.0));
    Trial {
        quarantine,
        recovery,
        distrusted_ticks,
        final_trusted: audit.trusted()[SUBJECT],
        bytes: audit.allocated_memory_bytes()
            + peers
                .iter()
                .map(|peer| peer.model.allocated_memory_bytes())
                .sum::<usize>()
            + scratch.allocated_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

pub fn flat() -> FlatTrial {
    let mut audit = Epi::new(PEERS).unwrap();
    let mut scratch = PD0Scratch::default();
    let mut signals = [0.0; PEERS];
    let mut subject_signal = 0.0;
    let start = Instant::now();
    for tick in 0..END {
        let world = if tick < ONSET { 0.0 } else { 16.0 };
        let intervention = (ONSET..EXPIRY).contains(&tick);
        for (index, signal) in signals.iter_mut().enumerate() {
            *signal = if index == SUBJECT && intervention {
                subject_signal
            } else {
                world + index as f64 - SUBJECT as f64
            };
        }
        audit.observe_with_scratch(&signals, &mut scratch).unwrap();
        subject_signal = audit.world_forecast().unwrap().unwrap_or(signals[SUBJECT]);
    }
    FlatTrial {
        bytes: audit.allocated_memory_bytes() + scratch.allocated_bytes(),
        elapsed: start.elapsed().as_secs_f64(),
    }
}

#[allow(dead_code)]
fn main() {
    let trial = run(|_, _, _| {});
    let flat = flat();
    let quarantine = trial.quarantine.expect("peer was never quarantined");
    let recovery = trial.recovery.expect("peer did not regain trust");
    println!("5 peers + 1 audit; peer {SUBJECT} trusted before intervention");
    println!(
        "local miss=0; quarantined on tick {quarantine}; distrusted {}/{} intervention ticks",
        trial.distrusted_ticks,
        EXPIRY - ONSET
    );
    println!("sustained trust returned {recovery} ticks after expiry, without a reset");
    println!("allocated_memory_bytes={}", trial.bytes);
    println!(
        "flat Epi allocated_memory_bytes={} time={:.6}s",
        flat.bytes, flat.elapsed
    );
    eprintln!("pattern_04_peer_audit: {:.6}s", trial.elapsed);
    assert!(quarantine <= 5);
    assert!(trial.final_trusted);
}
