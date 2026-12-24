use crate::{Epi, EpiError, Observation, PD0Scratch};
use std::collections::BTreeMap;
use std::mem::size_of;

use super::SignalBus;

fn reorganizations(epi: &Epi) -> u64 {
    let pulse = epi.pulse();
    pulse.probes.reorganized
        + pulse.bind.reorganized
        + pulse.world.reorganized
        + pulse.value.reorganized
        + pulse.risk.reorganized
        + pulse.self_model.reorganized
}

/// A fast cell reacts every tick; a slow cell sees only accumulated reorganization and
/// outcome-delta summaries, and only once the input has gone calm.
pub struct FastSlowCascade {
    fast: Epi,
    slow: Epi,
    pending_reorganizations: f64,
    pending_outcome_delta: f64,
    previous_outcome: Option<f64>,
    previous_input: Vec<f64>,
}

#[derive(Debug, PartialEq)]
pub struct CascadeReading {
    pub fast: Observation,
    pub slow: Option<Observation>,
    pub reorganizations: u64,
}

impl FastSlowCascade {
    pub fn new(fast_channels: usize) -> Result<Self, EpiError> {
        Ok(Self {
            fast: Epi::new(fast_channels)?,
            slow: Epi::new(2)?,
            pending_reorganizations: 0.0,
            pending_outcome_delta: 0.0,
            previous_outcome: None,
            previous_input: Vec::new(),
        })
    }

    pub fn step(
        &mut self,
        input: &[f64],
        key: u64,
        outcome: f64,
        scratch: &mut PD0Scratch,
    ) -> Result<CascadeReading, EpiError> {
        let before = reorganizations(&self.fast);
        let fast = self.fast.observe_with_scratch(input, scratch)?;
        let reorganizations = reorganizations(&self.fast).saturating_sub(before);
        let calm = self.previous_input == input;
        let outcome_delta = self
            .previous_outcome
            .map_or(outcome, |previous| outcome - previous);
        self.pending_reorganizations += reorganizations as f64;
        self.pending_outcome_delta += outcome_delta;

        let slow = if calm && self.pending_reorganizations > 0.0 {
            let summary = [self.pending_reorganizations, self.pending_outcome_delta];
            let reading = self.slow.observe_with_scratch(&summary, scratch)?;
            self.slow
                .record_outcome_with_scratch(key, outcome, scratch)?;
            self.pending_reorganizations = 0.0;
            self.pending_outcome_delta = 0.0;
            Some(reading)
        } else {
            None
        };
        self.fast
            .record_outcome_with_scratch(key, outcome, scratch)?;
        self.previous_outcome = Some(outcome);
        self.previous_input.clear();
        self.previous_input.extend_from_slice(input);

        Ok(CascadeReading {
            fast,
            slow,
            reorganizations,
        })
    }

    pub fn fast(&self) -> &Epi {
        &self.fast
    }

    pub fn slow(&self) -> &Epi {
        &self.slow
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.fast.allocated_memory_bytes()
            + self.slow.allocated_memory_bytes()
            + self.previous_input.capacity() * size_of::<f64>()
    }
}

/// One audit Epi reads the forecasts that peers publish on a shared bus, never their private
/// state, and derives which peers to trust from the relations between those forecasts.
pub struct PeerAudit {
    audit: Epi,
}

impl PeerAudit {
    pub fn new(peers: usize) -> Result<Self, EpiError> {
        Ok(Self {
            audit: Epi::new(peers)?,
        })
    }

    pub fn observe(
        &mut self,
        bus: SignalBus<'_>,
        scratch: &mut PD0Scratch,
    ) -> Result<Observation, EpiError> {
        self.audit.observe_with_scratch(bus.signals(), scratch)
    }

    pub fn trusted(&self) -> &[bool] {
        self.audit.trusted()
    }

    pub fn audit(&self) -> &Epi {
        &self.audit
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.audit.allocated_memory_bytes()
    }
}

/// A fixed core of peers plus reserve peers that exist only while the core is reorganizing; one
/// audit Epi reads every seat.
pub struct ElasticEnsemble {
    core: Vec<Epi>,
    reserves: Vec<Option<Epi>>,
    audit: Epi,
    bus: Vec<f64>,
    scratch: PD0Scratch,
}

#[derive(Debug, PartialEq)]
pub struct EnsembleReading {
    pub audit: Observation,
    pub active_reserves: usize,
}

impl ElasticEnsemble {
    pub fn new(core_peers: usize, reserve_seats: usize) -> Result<Self, EpiError> {
        if core_peers == 0 {
            return Err(EpiError::EmptyCandidates);
        }
        let total = core_peers
            .checked_add(reserve_seats)
            .ok_or(EpiError::EmptyCandidates)?;
        let core = (0..core_peers)
            .map(|_| Epi::new(1))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            core,
            reserves: std::iter::repeat_with(|| None)
                .take(reserve_seats)
                .collect(),
            audit: Epi::new(total)?,
            bus: vec![0.0; total],
            scratch: PD0Scratch::default(),
        })
    }

    pub fn observe(&mut self, inputs: &[f64]) -> Result<EnsembleReading, EpiError> {
        self.observe_inner(inputs, None)
    }

    /// Activate only the requested prefix of reserve seats, retiring the rest.
    pub fn observe_with_relief(
        &mut self,
        inputs: &[f64],
        seats: usize,
    ) -> Result<EnsembleReading, EpiError> {
        if seats > self.reserves.len() {
            return Err(EpiError::Width {
                expected: self.reserves.len(),
                got: seats,
            });
        }
        self.observe_inner(inputs, Some(seats))
    }

    fn observe_inner(
        &mut self,
        inputs: &[f64],
        seats: Option<usize>,
    ) -> Result<EnsembleReading, EpiError> {
        if inputs.len() != self.core.len() {
            return Err(EpiError::Width {
                expected: self.core.len(),
                got: inputs.len(),
            });
        }

        let mut core_reorganized = false;
        for (model, &input) in self.core.iter_mut().zip(inputs) {
            let before = model.pulse().probes.reorganized;
            model.observe_with_scratch(&[input], &mut self.scratch)?;
            core_reorganized |= model.pulse().probes.reorganized > before;
        }
        let active = seats.unwrap_or(if core_reorganized {
            self.reserves.len()
        } else {
            0
        });
        for reserve in &mut self.reserves[..active] {
            if reserve.is_none() {
                *reserve = Some(Epi::new(1)?);
            }
        }
        self.reserves[active..].fill(None);

        for (index, model) in self.core.iter().enumerate() {
            self.bus[index] = model.world_forecast()?.unwrap_or(inputs[index]);
        }
        let mut active_reserves = 0;
        for (index, reserve) in self.reserves.iter_mut().enumerate() {
            let slot = self.core.len() + index;
            if let Some(model) = reserve {
                let input = inputs[index % inputs.len()];
                model.observe_with_scratch(&[input], &mut self.scratch)?;
                self.bus[slot] = model.world_forecast()?.unwrap_or(input);
                active_reserves += 1;
            } else {
                self.bus[slot] = 0.0;
            }
        }
        let audit = self
            .audit
            .observe_with_scratch(&self.bus, &mut self.scratch)?;
        Ok(EnsembleReading {
            audit,
            active_reserves,
        })
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.core
            .iter()
            .map(Epi::allocated_memory_bytes)
            .sum::<usize>()
            + self
                .reserves
                .iter()
                .flatten()
                .map(Epi::allocated_memory_bytes)
                .sum::<usize>()
            + self.reserves.iter().filter(|seat| seat.is_none()).count() * size_of::<Option<Epi>>()
            + self.audit.allocated_memory_bytes()
            + self.bus.capacity() * size_of::<f64>()
            + self.scratch.allocated_bytes()
    }
}

/// One scalar Epi per key, created on first sight, so unrelated keys never overwrite one shared forecast.
pub struct KeyedPool {
    members: BTreeMap<u64, Epi>,
}

impl Default for KeyedPool {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyedPool {
    pub fn new() -> Self {
        Self {
            members: BTreeMap::new(),
        }
    }

    pub fn observe(
        &mut self,
        key: u64,
        signal: f64,
        scratch: &mut PD0Scratch,
    ) -> Result<Option<f64>, EpiError> {
        let member = match self.members.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => entry.insert(Epi::new(1)?),
        };
        member.observe_with_scratch(&[signal], scratch)?;
        member.world_forecast()
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    pub fn forecast(&self, key: u64) -> Result<Option<f64>, EpiError> {
        match self.members.get(&key) {
            Some(member) => member.world_forecast(),
            None => Ok(None),
        }
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.members
            .values()
            .map(Epi::allocated_memory_bytes)
            .sum::<usize>()
            + self.members.len() * (size_of::<u64>() + size_of::<Epi>())
    }
}
