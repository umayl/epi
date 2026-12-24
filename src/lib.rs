pub use pd0::{Forecaster, PD0Lattice, PD0Scratch, Pd0Error};

use std::{cmp::Ordering, collections::BTreeMap, fmt, mem::size_of};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod legacy;
pub mod patterns;

#[derive(Debug, Clone, PartialEq)]
pub enum EpiError {
    Pd0(Pd0Error),
    Width { expected: usize, got: usize },
    NonFinite { at: usize, x: f64 },
    EmptyCandidates,
}

impl From<Pd0Error> for EpiError {
    fn from(error: Pd0Error) -> Self {
        Self::Pd0(error)
    }
}

impl fmt::Display for EpiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pd0(error) => error.fmt(f),
            Self::Width { expected, got } => write!(f, "expected {expected} inputs, got {got}"),
            Self::NonFinite { at, x } => write!(f, "input at {at} is not finite: {x}"),
            Self::EmptyCandidates => f.write_str("no candidates to choose from"),
        }
    }
}

impl std::error::Error for EpiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pd0(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    pub pred: Option<f64>,
    pub u_hat: f64,
    pub u: f64,
    pub miss: f64,
    pub settle: u32,
    pub anchors: usize,
}

#[derive(Clone)]
pub struct Probe {
    forecaster: Forecaster,
    check: bool,
    pulse: LayerPulse,
}

impl Probe {
    pub fn new(side: usize, check: bool) -> Result<Self, EpiError> {
        Ok(Self {
            forecaster: Forecaster::new(side, true)?,
            check,
            pulse: LayerPulse::default(),
        })
    }

    pub fn step(&mut self, x: f64) -> Result<Reading, EpiError> {
        let reading = self.forecaster.observe(x, self.check)?;
        let settle = self.lattice().last_settle();
        self.pulse.count(settle);
        Ok(Reading {
            pred: reading.pred,
            u_hat: reading.u_hat,
            u: reading.u,
            miss: (reading.u - reading.u_hat).abs(),
            settle,
            anchors: self.lattice().anchor_count(),
        })
    }

    pub fn forecast(&self) -> Result<Option<f64>, EpiError> {
        Ok(self.forecaster.forecast()?)
    }

    pub fn lattice(&self) -> &PD0Lattice {
        self.forecaster.lattice()
    }

    pub fn bounds(&self) -> Option<(f64, f64)> {
        self.forecaster.bounds()
    }

    pub fn steps(&self) -> u64 {
        self.pulse.steps
    }

    pub fn reorganized(&self) -> u64 {
        self.pulse.reorganized
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayerPulse {
    pub steps: u64,
    pub reorganized: u64,
}

impl LayerPulse {
    fn count(&mut self, settle: u32) {
        self.steps += 1;
        self.reorganized += u64::from(settle > 1);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pulse {
    pub probes: LayerPulse,
    pub bind: LayerPulse,
    pub world: LayerPulse,
    pub value: LayerPulse,
    pub risk: LayerPulse,
    pub self_model: LayerPulse,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub world_forecast: Option<f64>,
    pub fused: Option<f64>,
    pub trusted: Vec<bool>,
    pub pulse: Pulse,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Binding {
    pub i: usize,
    pub j: usize,
    pub gap_now: Option<f64>,
    pub gap_mean: Option<f64>,
    pub steps: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfForecast {
    pub world: Option<f64>,
    pub value: Option<f64>,
}

fn storage<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

#[derive(Clone)]
struct ProbePool {
    lattices: Vec<PD0Lattice>,
    min_seen: Vec<f64>,
    max_seen: Vec<f64>,
    last_hat: Vec<f64>,
    initial_hat: f64,
    scratch: Option<Box<PD0Scratch>>,
    check: bool,
}

impl ProbePool {
    fn new(side: usize, check: bool) -> Result<Self, EpiError> {
        let blank = PD0Lattice::new(side)?;
        Ok(Self {
            initial_hat: blank.readout(true)?,
            scratch: None,
            lattices: vec![blank],
            min_seen: Vec::new(),
            max_seen: Vec::new(),
            last_hat: Vec::new(),
            check,
        })
    }

    fn lattice_bytes(&self) -> usize {
        let state = self.lattices[0].state_bytes();
        state.persistent + state.transient + state.geometry
    }

    fn bytes(&self) -> usize {
        storage(&self.lattices)
            + self.lattices.len() * self.lattice_bytes()
            + self.scratch.as_ref().map_or(0, |scratch| {
                size_of::<PD0Scratch>() + scratch.allocated_bytes()
            })
            + storage(&self.min_seen)
            + storage(&self.max_seen)
            + storage(&self.last_hat)
    }

    // Only the prefix covered by the three scalar arrays has been assigned.
    fn warm(&mut self, count: usize) -> Result<(), EpiError> {
        let end = self.last_hat.len() + count;
        if end > self.lattices.len() {
            let blank = PD0Lattice::new(self.lattices[0].side())?;
            self.lattices.reserve_exact(end - self.lattices.len());
            self.lattices.resize(end, blank);
        }
        self.min_seen.reserve_exact(count);
        self.max_seen.reserve_exact(count);
        self.last_hat.reserve_exact(count);
        Ok(())
    }

    fn claim(&mut self, count: usize) -> Result<usize, EpiError> {
        let start = self.last_hat.len();
        self.warm(count)?;
        self.min_seen.resize(start + count, f64::INFINITY);
        self.max_seen.resize(start + count, f64::NEG_INFINITY);
        self.last_hat.resize(start + count, self.initial_hat);
        Ok(start)
    }

    fn step(
        &mut self,
        id: usize,
        x: f64,
        pulse: &mut LayerPulse,
        scratch: &mut PD0Scratch,
    ) -> Result<f64, EpiError> {
        let (u, (low, high)) = pd0::normalize(x, self.bounds(id))?;
        let hat = self.last_hat[id];
        let lattice = &mut self.lattices[id];
        self.last_hat[id] = lattice.observe_scalar(u, hat, self.check, scratch)?;
        pulse.count(lattice.last_settle());
        self.min_seen[id] = low;
        self.max_seen[id] = high;
        Ok((u - hat).abs())
    }

    /// Steps probes `start + k` for every `Some` input. Probes are independent and pulse counts
    /// commute, so the result matches the serial loop.
    #[cfg(feature = "parallel")]
    fn step_parallel(
        &mut self,
        start: usize,
        xs: &[Option<f64>],
        pulse: &mut LayerPulse,
    ) -> Result<(), EpiError> {
        let ids = start..start + xs.len();
        let cells = self.lattices[0].cells();
        let check = self.check;
        let results = self.lattices[ids.clone()]
            .par_iter_mut()
            .zip(self.min_seen[ids.clone()].par_iter_mut())
            .zip(self.max_seen[ids.clone()].par_iter_mut())
            .zip(self.last_hat[ids].par_iter_mut())
            .zip(xs.par_iter())
            .filter_map(|(probe, &x)| Some((probe, x?)))
            .map_init(
                || PD0Scratch::with_capacity(cells),
                |scratch, ((((lattice, low_seen), high_seen), last_hat), x)| {
                    let bounds = (*low_seen, *high_seen);
                    let bounds = (bounds.0 <= bounds.1).then_some(bounds);
                    let (u, (low, high)) = pd0::normalize(x, bounds)?;
                    *last_hat = lattice.observe_scalar(u, *last_hat, check, scratch)?;
                    *low_seen = low;
                    *high_seen = high;
                    Ok(lattice.last_settle())
                },
            )
            .collect::<Result<Vec<_>, EpiError>>()?;
        for settle in results {
            pulse.count(settle);
        }
        Ok(())
    }

    fn bounds(&self, id: usize) -> Option<(f64, f64)> {
        let bounds = (self.min_seen[id], self.max_seen[id]);
        (bounds.0 <= bounds.1).then_some(bounds)
    }

    fn forecast(&self, id: usize) -> Option<f64> {
        self.bounds(id)
            .map(|(low, high)| low + self.last_hat[id] * (high - low))
    }

    /// Highest anchored level, or the forecast before any anchor forms.
    fn ceiling(&self, id: usize) -> Option<f64> {
        let forecast = self.forecast(id)?;
        let (low, high) = (self.min_seen[id], self.max_seen[id]);
        let lattice = &self.lattices[id];
        let maximum = lattice
            .anchors()
            .iter()
            .zip(lattice.mu())
            .filter_map(|(&yes, &mu)| yes.then_some(low + mu * (high - low)))
            .max_by(|&a, &b| ascending(a, b));
        Some(maximum.unwrap_or(forecast))
    }
}

const WORD: usize = u64::BITS as usize;

#[derive(Clone)]
struct TrustCache {
    predicted_gaps: Vec<f64>,
    channel_scores: Vec<f64>,
    dirty: Vec<u64>,
    trusted_bits: Vec<u64>,
    trusted: Vec<bool>,
    scratch: Vec<f64>,
}

impl TrustCache {
    fn new(n: usize) -> Self {
        Self {
            predicted_gaps: Vec::new(),
            channel_scores: Vec::new(),
            dirty: vec![0; n.div_ceil(WORD)],
            trusted_bits: vec![u64::MAX; n.div_ceil(WORD)],
            trusted: vec![true; n],
            scratch: Vec::with_capacity(n),
        }
    }

    fn bytes(&self) -> usize {
        storage(&self.predicted_gaps)
            + storage(&self.channel_scores)
            + storage(&self.dirty)
            + storage(&self.trusted_bits)
            + storage(&self.trusted)
            + storage(&self.scratch)
    }

    fn prepare(&mut self) {
        let n = self.trusted.len();
        self.predicted_gaps.resize(n * n, 0.0);
        self.channel_scores.resize(n, 0.0);
    }

    fn update(&mut self, i: usize, j: usize, gap: f64, first: bool) {
        let n = self.trusted.len();
        if first || self.predicted_gaps[i * n + j] != gap {
            self.predicted_gaps[i * n + j] = gap;
            self.predicted_gaps[j * n + i] = gap;
            self.dirty[i / WORD] |= 1 << (i % WORD);
            self.dirty[j / WORD] |= 1 << (j % WORD);
        }
    }

    fn rank(&mut self) {
        if self.dirty.iter().all(|&bits| bits == 0) {
            return;
        }
        let n = self.trusted.len();
        for (word, bits) in self.dirty.iter_mut().enumerate() {
            while *bits != 0 {
                let i = word * WORD + bits.trailing_zeros() as usize;
                *bits &= *bits - 1;
                let row = &self.predicted_gaps[i * n..(i + 1) * n];
                self.scratch.clear();
                self.scratch.extend_from_slice(&row[..i]);
                self.scratch.extend_from_slice(&row[i + 1..]);
                self.channel_scores[i] = median(&mut self.scratch).expect("nonempty gap row");
            }
        }
        self.scratch.clone_from(&self.channel_scores);
        let cutoff = median(&mut self.scratch).expect("nonempty scores");
        // Even a clean row can cross a moving cutoff.
        self.trusted_bits.fill(0);
        for (i, &score) in self.channel_scores.iter().enumerate() {
            self.trusted[i] = score <= cutoff;
            if self.trusted[i] {
                self.trusted_bits[i / WORD] |= 1 << (i % WORD);
            }
        }
    }

    fn fuse(&mut self, x: &[f64]) -> Option<f64> {
        self.scratch.clear();
        for (word, chunk) in x.chunks(WORD).enumerate() {
            let mut bits = self.trusted_bits[word] & (u64::MAX >> (WORD - chunk.len()));
            while bits != 0 {
                self.scratch.push(chunk[bits.trailing_zeros() as usize]);
                bits &= bits - 1;
            }
        }
        median(&mut self.scratch)
    }
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}

#[derive(Clone, Default)]
struct PairStats {
    sum: f64,
    steps: u64,
}

/// The risk probe is always the slot after the value probe. Only `record_outcome` moves it,
/// so its anchored ceiling is cached there instead of rescanned by every `choose`.
#[derive(Clone)]
struct KeyState {
    value: usize,
    outcomes: u64,
    risk: Option<f64>,
}

#[derive(Clone)]
pub struct Epi {
    bind: bool,
    risk: bool,
    #[cfg(feature = "parallel")]
    parallel_probes: bool,
    pool: ProbePool,
    pair_start: usize,
    pairs: Vec<PairStats>,
    prev_x: Vec<f64>,
    trust: TrustCache,
    world: usize,
    self_world: usize,
    self_value: usize,
    last_self_value_miss: Option<f64>,
    keys: BTreeMap<u64, KeyState>,
    pulse: Pulse,
}

fn ascending(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).expect("non-finite derived comparison")
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let middle = values.len() / 2;
    let even = values.len() % 2 == 0;
    // Stable ties matter only for opposite-signed zeros. Preserve their two
    // possible middle ranks before selection rearranges the slice.
    if values.iter().any(|v| v.to_bits() == (-0.0f64).to_bits()) {
        let negative = values.iter().filter(|&&v| v < 0.0).count();
        let zero_at = |rank: usize| {
            values
                .iter()
                .copied()
                .filter(|&v| v == 0.0)
                .nth(rank.checked_sub(negative)?)
        };
        if let Some(upper) = zero_at(middle) {
            if !even {
                return Some(upper);
            }
            if let Some(lower) = zero_at(middle - 1) {
                return Some((lower + upper) / 2.0);
            }
        }
    }
    let (lower, upper, _) = values.select_nth_unstable_by(middle, |a, b| ascending(*a, *b));
    Some(if even {
        let lower_middle = lower
            .iter()
            .copied()
            .max_by(|a, b| ascending(*a, *b))
            .expect("an even non-empty set has a lower middle value");
        (lower_middle + *upper) / 2.0
    } else {
        *upper
    })
}

impl Epi {
    pub fn new(channels: usize) -> Result<Self, EpiError> {
        Self::build(channels, 16, true, true, cfg!(debug_assertions))
    }

    pub fn with_resolution(channels: usize, side: usize) -> Result<Self, EpiError> {
        Self::build(channels, side, true, true, cfg!(debug_assertions))
    }

    /// Constructs an instance for registered bind/risk ablation experiments.
    ///
    /// Risk probes continue to update when `risk` is false; that flag excludes risk
    /// estimates from `choose`.
    #[cfg(feature = "ablation")]
    pub fn with_ablation(
        channels: usize,
        side: usize,
        bind: bool,
        risk: bool,
        check: bool,
    ) -> Result<Self, EpiError> {
        Self::build(channels, side, bind, risk, check)
    }

    fn build(
        channels: usize,
        side: usize,
        bind: bool,
        risk: bool,
        check: bool,
    ) -> Result<Self, EpiError> {
        let mut pool = ProbePool::new(side, check)?;
        let world = channels;
        let self_world = world + 1;
        let self_value = self_world + 1;
        pool.claim(self_value + 1)?;
        Ok(Self {
            bind,
            risk,
            #[cfg(feature = "parallel")]
            parallel_probes: true,
            pool,
            pair_start: 0,
            pairs: Vec::new(),
            prev_x: Vec::with_capacity(channels),
            trust: TrustCache::new(channels),
            world,
            self_world,
            self_value,
            last_self_value_miss: None,
            keys: BTreeMap::new(),
            pulse: Pulse::default(),
        })
    }

    pub fn channels(&self) -> usize {
        self.trust.trusted.len()
    }

    fn pair_count(&self) -> usize {
        let n = self.channels();
        if self.bind {
            n * n.saturating_sub(1) / 2
        } else {
            0
        }
    }

    /// Warm unused probe slots within a logical byte budget, not a learning cap.
    /// The budget includes newly reserved scratch. Never shrinks the pool.
    pub fn preallocate_bytes(&mut self, bytes: usize) -> Result<(), EpiError> {
        let slot =
            self.pool.lattice_bytes() + size_of::<PD0Lattice>() + size_of::<(f64, f64, f64)>();
        // Measure a real reservation: its buffer set belongs to pd0 and may grow.
        let candidate = self
            .pool
            .scratch
            .is_none()
            .then(|| Box::new(PD0Scratch::with_capacity(self.pool.lattices[0].cells())));
        let scratch_bytes = self
            .pool
            .scratch
            .as_deref()
            .or(candidate.as_deref())
            .map_or(0, |scratch| {
                size_of::<PD0Scratch>() + scratch.allocated_bytes()
            });
        let has_scratch = self.pool.scratch.is_some();
        let reserve_scratch = !has_scratch && bytes >= scratch_bytes;
        if reserve_scratch {
            self.pool.scratch = candidate;
        }
        let charged_scratch = has_scratch || reserve_scratch;
        self.pool
            .warm(bytes.saturating_sub(if charged_scratch { scratch_bytes } else { 0 }) / slot)
    }

    /// Materialize all fixed-width probes and trust buffers without observing data.
    /// New outcome keys still grow the pool on demand.
    pub fn preallocate_full(&mut self) -> Result<(), EpiError> {
        self.preallocate_pairs()?;
        if self.pool.scratch.is_none() {
            self.pool.scratch = Some(Box::new(PD0Scratch::with_capacity(
                self.pool.lattices[0].cells(),
            )));
        }
        Ok(())
    }

    fn preallocate_pairs(&mut self) -> Result<(), EpiError> {
        let count = self.pair_count();
        if count != 0 && self.pairs.is_empty() {
            // Every pair steps on the first vector, so a single range suffices.
            self.pair_start = self.pool.claim(count)?;
            self.pairs.resize(count, PairStats::default());
            self.trust.prepare();
        }
        Ok(())
    }

    /// Returns the logical bytes held by currently materialized probes and Epi-owned buffers.
    ///
    /// Allocator metadata, PD0 vector spare capacity, and BTreeMap node-layout overhead are
    /// excluded.
    pub fn allocated_memory_bytes(&self) -> usize {
        size_of::<Self>()
            + self.pool.bytes()
            + self.trust.bytes()
            + storage(&self.pairs)
            + storage(&self.prev_x)
            + self.keys.len() * (size_of::<u64>() + size_of::<KeyState>())
    }

    /// Set to `false` when independent instances already occupy the pool.
    /// Probe jobs are enabled by default. `observe_with_scratch` stays sequential.
    #[cfg(feature = "parallel")]
    #[must_use]
    pub fn with_probe_parallelism(mut self, enabled: bool) -> Self {
        self.parallel_probes = enabled;
        self
    }

    pub fn observe(&mut self, x: &[f64]) -> Result<Observation, EpiError> {
        if self.pool.scratch.is_none() {
            self.pool.scratch = Some(Box::new(PD0Scratch::default()));
        }
        let mut scratch = self.pool.scratch.take().expect("scratch was initialized");
        let result = self.observe_inner(x, &mut scratch, true);
        self.pool.scratch = Some(scratch);
        result
    }

    /// Observe with a caller-owned pd0 workspace shared by sequential Epi agents.
    pub fn observe_with_scratch(
        &mut self,
        x: &[f64],
        scratch: &mut PD0Scratch,
    ) -> Result<Observation, EpiError> {
        self.observe_inner(x, scratch, false)
    }

    fn observe_inner(
        &mut self,
        x: &[f64],
        scratch: &mut PD0Scratch,
        allow_parallel: bool,
    ) -> Result<Observation, EpiError> {
        if x.len() != self.channels() {
            return Err(EpiError::Width {
                expected: self.channels(),
                got: x.len(),
            });
        }
        for (at, &x) in x.iter().enumerate() {
            if !x.is_finite() {
                return Err(EpiError::NonFinite { at, x });
            }
        }
        let world_forecast = self.world_forecast()?;
        #[cfg(feature = "parallel")]
        let allow_parallel =
            allow_parallel && self.parallel_probes && rayon::current_num_threads() > 1;
        #[cfg(feature = "parallel")]
        if allow_parallel && x.len() > rayon::current_num_threads() {
            let inputs: Vec<_> = x.iter().copied().map(Some).collect();
            self.pool
                .step_parallel(0, &inputs, &mut self.pulse.probes)?;
        } else {
            for (i, &x) in x.iter().enumerate() {
                self.pool.step(i, x, &mut self.pulse.probes, scratch)?;
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (i, &x) in x.iter().enumerate() {
            self.pool.step(i, x, &mut self.pulse.probes, scratch)?;
        }
        if self.bind && self.prev_x != x {
            self.preallocate_pairs()?;
            self.step_pairs(x, scratch, allow_parallel)?;
            self.trust.rank();
        }
        self.prev_x.clear();
        self.prev_x.extend_from_slice(x);
        let fused = self.trust.fuse(x);
        if let Some(fused) = fused {
            let miss = self
                .pool
                .step(self.world, fused, &mut self.pulse.world, scratch)?;
            self.pool
                .step(self.self_world, miss, &mut self.pulse.self_model, scratch)?;
        }
        Ok(Observation {
            world_forecast,
            fused,
            trusted: self.trust.trusted.clone(),
            pulse: self.pulse,
        })
    }

    pub fn trusted(&self) -> &[bool] {
        &self.trust.trusted
    }

    /// A pair steps on the first frame and whenever either endpoint changes.
    fn pair_moved(&self, x: &[f64], i: usize, j: usize) -> bool {
        self.prev_x.is_empty() || x[i] != self.prev_x[i] || x[j] != self.prev_x[j]
    }

    fn record_gap(&mut self, k: usize, i: usize, j: usize) {
        let now = self
            .pool
            .forecast(self.pair_start + k)
            .expect("observed pair");
        let pair = &mut self.pairs[k];
        self.trust.update(i, j, now, pair.steps == 0);
        pair.sum += now;
        pair.steps += 1;
    }

    fn step_pairs(
        &mut self,
        x: &[f64],
        scratch: &mut PD0Scratch,
        allow_parallel: bool,
    ) -> Result<(), EpiError> {
        #[cfg(feature = "parallel")]
        let done = if allow_parallel {
            self.step_pairs_parallel(x)?
        } else {
            0
        };
        #[cfg(not(feature = "parallel"))]
        let done = {
            let _ = allow_parallel;
            0
        };
        for (k, (i, j)) in pairs(x.len()).enumerate().skip(done) {
            if self.pair_moved(x, i, j) {
                let id = self.pair_start + k;
                self.pool
                    .step(id, (x[i] - x[j]).abs(), &mut self.pulse.bind, scratch)?;
                self.record_gap(k, i, j);
            }
        }
        Ok(())
    }

    /// Steps the moved pairs across Rayon workers and returns how many leading pairs it
    /// handled. Trust and running gaps are then updated in pair order.
    #[cfg(feature = "parallel")]
    fn step_pairs_parallel(&mut self, x: &[f64]) -> Result<usize, EpiError> {
        let mut gaps: Vec<_> = pairs(x.len())
            .map(|(i, j)| self.pair_moved(x, i, j).then(|| (x[i] - x[j]).abs()))
            .collect();
        // An overflowing gap is rejected before its probe changes. Leave it to the serial
        // loop so the error and every earlier update match the serial path.
        if let Some(end) = gaps
            .iter()
            .position(|gap| gap.is_some_and(|g| !g.is_finite()))
        {
            gaps.truncate(end);
        }
        if gaps.iter().flatten().count() <= rayon::current_num_threads() {
            return Ok(0);
        }
        self.pool
            .step_parallel(self.pair_start, &gaps, &mut self.pulse.bind)?;
        for ((k, (i, j)), gap) in pairs(x.len()).enumerate().zip(&gaps) {
            if gap.is_some() {
                self.record_gap(k, i, j);
            }
        }
        Ok(gaps.len())
    }

    /// Pair bindings in construction order without allocating or sorting.
    pub fn pair_bindings(&self) -> impl Iterator<Item = Binding> + '_ {
        pairs(self.channels())
            .enumerate()
            .filter_map(move |(k, (i, j))| {
                if !self.bind {
                    return None;
                }
                let pair = self.pairs.get(k).filter(|p| p.steps != 0);
                Some(Binding {
                    i,
                    j,
                    gap_now: pair.map(|_| self.trust.predicted_gaps[i * self.channels() + j]),
                    gap_mean: pair.map(|p| p.sum / p.steps as f64),
                    steps: pair.map_or(0, |p| p.steps),
                })
            })
    }

    /// Bindings sorted by running mean gap, preserving the original public ordering.
    pub fn bindings(&self) -> Vec<Binding> {
        let mut bindings: Vec<_> = self.pair_bindings().collect();
        bindings.sort_by(|a, b| {
            match (a.gap_mean, b.gap_mean) {
                (Some(a), Some(b)) => ascending(a, b),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            }
            .then_with(|| (a.i, a.j).cmp(&(b.i, b.j)))
        });
        bindings
    }

    pub fn world_forecast(&self) -> Result<Option<f64>, EpiError> {
        Ok(self.pool.forecast(self.world))
    }

    pub fn self_forecast(&self) -> Result<SelfForecast, EpiError> {
        Ok(SelfForecast {
            world: self.pool.forecast(self.self_world),
            value: self.pool.forecast(self.self_value),
        })
    }

    /// Normalized miss on the most recent value-side self-model step.
    pub fn last_self_value_miss(&self) -> Option<f64> {
        self.last_self_value_miss
    }

    pub fn record_outcome(&mut self, key: u64, y: f64) -> Result<(), EpiError> {
        if self.pool.scratch.is_none() {
            self.pool.scratch = Some(Box::new(PD0Scratch::default()));
        }
        let mut scratch = self.pool.scratch.take().expect("scratch was initialized");
        let result = self.record_outcome_with_scratch(key, y, &mut scratch);
        self.pool.scratch = Some(scratch);
        result
    }

    /// Record an outcome using a caller-owned pd0 workspace.
    pub fn record_outcome_with_scratch(
        &mut self,
        key: u64,
        y: f64,
        scratch: &mut PD0Scratch,
    ) -> Result<(), EpiError> {
        if !y.is_finite() {
            return Err(EpiError::NonFinite { at: 0, x: y });
        }
        let value = match self.keys.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.get().value,
            std::collections::btree_map::Entry::Vacant(entry) => {
                let value = self.pool.claim(2)?;
                entry
                    .insert(KeyState {
                        value,
                        outcomes: 0,
                        risk: None,
                    })
                    .value
            }
        };
        let result = self.step_outcome(value, y, scratch);
        // Refresh even after an error: the risk probe steps first and may already have moved.
        let risk = self.pool.ceiling(value + 1);
        let state = self.keys.get_mut(&key).expect("recorded key");
        state.risk = risk;
        state.outcomes += u64::from(result.is_ok());
        result
    }

    fn step_outcome(
        &mut self,
        value: usize,
        y: f64,
        scratch: &mut PD0Scratch,
    ) -> Result<(), EpiError> {
        if let Some(v) = self.pool.forecast(value) {
            self.pool
                .step(value + 1, (y - v).abs(), &mut self.pulse.risk, scratch)?;
        }
        let miss = self.pool.step(value, y, &mut self.pulse.value, scratch)?;
        self.last_self_value_miss =
            Some(
                self.pool
                    .step(self.self_value, miss, &mut self.pulse.self_model, scratch)?,
            );
        Ok(())
    }

    pub fn value(&self, key: u64) -> Result<Option<f64>, EpiError> {
        Ok(self
            .keys
            .get(&key)
            .and_then(|state| self.pool.forecast(state.value)))
    }

    pub fn risk(&self, key: u64) -> Result<Option<f64>, EpiError> {
        Ok(self.keys.get(&key).and_then(|state| state.risk))
    }

    pub fn outcomes(&self, key: u64) -> u64 {
        self.keys.get(&key).map_or(0, |state| state.outcomes)
    }

    pub fn choose(&self, candidates: &[u64]) -> Result<u64, EpiError> {
        if candidates.is_empty() {
            return Err(EpiError::EmptyCandidates);
        }
        let estimate = |state: &KeyState| {
            (
                self.pool.forecast(state.value),
                state.risk.filter(|_| self.risk),
            )
        };
        let mut values = Vec::with_capacity(self.keys.len());
        let mut risks = Vec::with_capacity(self.keys.len());
        for state in self.keys.values() {
            let (v, r) = estimate(state);
            values.extend(v);
            risks.extend(r);
        }
        let v_fill = median(&mut values).unwrap_or(0.0);
        let rho_fill = median(&mut risks).unwrap_or(0.0);
        let score = |key| {
            let ((v, r), outcomes) = self
                .keys
                .get(&key)
                .map_or(((None, None), 0), |state| (estimate(state), state.outcomes));
            (v.unwrap_or(v_fill) - r.unwrap_or(rho_fill), outcomes, key)
        };
        let mut best = score(candidates[0]);
        for &key in &candidates[1..] {
            let next = score(key);
            if ascending(next.0, best.0).then_with(|| (best.1, best.2).cmp(&(next.1, next.2)))
                == Ordering::Greater
            {
                best = next;
            }
        }
        Ok(best.2)
    }

    pub fn value_lattice(&self, key: u64) -> Option<&PD0Lattice> {
        Some(&self.pool.lattices[self.keys.get(&key)?.value])
    }

    pub fn risk_lattice(&self, key: u64) -> Option<&PD0Lattice> {
        Some(&self.pool.lattices[self.keys.get(&key)?.value + 1])
    }

    pub fn pulse(&self) -> Pulse {
        self.pulse
    }
}

/// Row-major ASCII view, with a newline after each row.
pub fn render(lattice: &PD0Lattice) -> String {
    let side = lattice.side();
    let mut text = String::with_capacity(lattice.cells() + side);
    for i in 0..lattice.cells() {
        let d = lattice.d()[i];
        text.push(if lattice.anchors()[i] {
            '#'
        } else if d == 0 && lattice.neighbors(i).iter().any(|&a| lattice.defends(a, i)) {
            '0'
        } else if d > 0 {
            '+'
        } else {
            '.'
        });
        if (i + 1) % side == 0 {
            text.push('\n');
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::{ascending, median, Epi};

    #[test]
    fn pair_bindings_match_the_existing_sorted_bindings() {
        let channels = 2 * 2;
        let mut epi = Epi::with_resolution(channels, 16 / 2).unwrap();
        for row in [[0.0, 1.0, 2.0, 1.0], [1.0, 2.0, 1.0, 2.0]] {
            epi.observe(&row).unwrap();
        }
        let mut expected = epi.pair_bindings().collect::<Vec<_>>();
        expected.sort_by(|a, b| {
            match (a.gap_mean, b.gap_mean) {
                (Some(a), Some(b)) => ascending(a, b),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            }
            .then_with(|| (a.i, a.j).cmp(&(b.i, b.j)))
        });
        assert_eq!(epi.bindings(), expected);
        assert_eq!(epi.pair_bindings().count(), channels * (channels - 1) / 2);
    }

    #[test]
    fn cached_risk_tracks_every_risk_probe() {
        let mut epi = Epi::with_resolution(1, 16).unwrap();
        for (t, key) in [1, 2, 1, 1, 2, 16, 1, 16, 2].into_iter().enumerate() {
            epi.record_outcome(key, (t * t) as f64).unwrap();
            for state in epi.keys.values() {
                assert_eq!(state.risk, epi.pool.ceiling(state.value + 1));
            }
        }
        assert!(epi.risk(1).unwrap().is_some());
    }

    #[test]
    fn selection_median_matches_stable_sort_for_finite_values() {
        let cases = [
            vec![],
            vec![2.0],
            vec![2.0, -1.0, 1.0],
            vec![2.0, -1.0, 1.0, 0.0],
            vec![-0.0, -0.0, -0.0, 0.0],
            vec![0.0, -0.0, 0.0],
        ];
        for mut values in cases {
            let mut sorted = values.clone();
            sorted.sort_by(|a, b| ascending(*a, *b));
            let expected = if sorted.is_empty() {
                None
            } else {
                let middle = sorted.len() / 2;
                Some(if sorted.len() % 2 == 0 {
                    (sorted[middle - 1] + sorted[middle]) / 2.0
                } else {
                    sorted[middle]
                })
            };
            assert_eq!(
                median(&mut values).map(f64::to_bits),
                expected.map(f64::to_bits)
            );
        }
    }
}
