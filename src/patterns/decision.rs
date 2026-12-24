use crate::{Epi, EpiError, Observation, PD0Scratch};

pub struct CounterfactualCandidate<'a> {
    pub key: u64,
    pub input: &'a [f64],
    pub outcome: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CounterfactualScore {
    pub key: u64,
    pub predicted_value: f64,
    pub risk: f64,
    pub score: f64,
}

/// Previews each candidate on a clone of the actor and ranks it by predicted value minus risk;
/// the actor itself never learns from a preview.
pub struct CounterfactualPlanner {
    actor: Epi,
    peak_preview_bytes: usize,
}

impl CounterfactualPlanner {
    pub fn new(actor: Epi) -> Self {
        Self {
            actor,
            peak_preview_bytes: 0,
        }
    }

    pub fn evaluate(
        &mut self,
        candidates: &[CounterfactualCandidate<'_>],
        scratch: &mut PD0Scratch,
    ) -> Result<Vec<CounterfactualScore>, EpiError> {
        let mut scores = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let mut simulator = self.actor.clone();
            simulator.observe_with_scratch(candidate.input, scratch)?;
            let predicted_value = simulator.value(candidate.key)?.unwrap_or(candidate.outcome);
            simulator.record_outcome_with_scratch(candidate.key, candidate.outcome, scratch)?;
            let risk = simulator.risk(candidate.key)?.unwrap_or(0.0);
            self.peak_preview_bytes = self
                .peak_preview_bytes
                .max(simulator.allocated_memory_bytes());
            scores.push(CounterfactualScore {
                key: candidate.key,
                predicted_value,
                risk,
                score: predicted_value - risk,
            });
        }
        Ok(scores)
    }

    pub fn choose(
        &mut self,
        candidates: &[CounterfactualCandidate<'_>],
        scratch: &mut PD0Scratch,
    ) -> Result<CounterfactualScore, EpiError> {
        self.evaluate(candidates, scratch)?
            .into_iter()
            .max_by(|a, b| a.score.total_cmp(&b.score).then_with(|| b.key.cmp(&a.key)))
            .ok_or(EpiError::EmptyCandidates)
    }

    pub fn actor(&self) -> &Epi {
        &self.actor
    }

    pub fn actor_mut(&mut self) -> &mut Epi {
        &mut self.actor
    }

    pub fn peak_preview_bytes(&self) -> usize {
        self.peak_preview_bytes
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.actor.allocated_memory_bytes()
    }
}

/// Routes between tools by recording each tool's realized cost as a negative outcome, so
/// ordinary Epi choice learns which tool pays off in the current context.
pub struct CostRouter {
    model: Epi,
}

impl CostRouter {
    pub fn new(context_channels: usize) -> Result<Self, EpiError> {
        Ok(Self {
            model: Epi::new(context_channels)?,
        })
    }

    pub fn observe(
        &mut self,
        context: &[f64],
        scratch: &mut PD0Scratch,
    ) -> Result<Observation, EpiError> {
        self.model.observe_with_scratch(context, scratch)
    }

    pub fn choose(&self, tools: &[u64]) -> Result<u64, EpiError> {
        self.model.choose(tools)
    }

    pub fn record_cost(
        &mut self,
        tool: u64,
        realized_cost: f64,
        scratch: &mut PD0Scratch,
    ) -> Result<(), EpiError> {
        self.model
            .record_outcome_with_scratch(tool, -realized_cost, scratch)
    }

    pub fn model(&self) -> &Epi {
        &self.model
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.model.allocated_memory_bytes()
    }
}
