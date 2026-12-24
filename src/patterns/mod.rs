//! Common ways to compose Epi cells, grouped by what the composition is for:
//!
//! - **Decision:** [`CounterfactualPlanner`], [`CostRouter`].
//! - **Ensembles:** [`PeerAudit`], [`ElasticEnsemble`], [`FastSlowCascade`], [`KeyedPool`].
//! - **Attention:** [`QuadrantTree`] (spatial), [`BackoffTree`] (categorical).
//! - **Perception:** [`ObjectSegmenter`], [`RelationTracker`].
//!
//! [`SignalBus`] is the shared zero-copy view several of them read. The catalog is not exhaustive.

mod attention;
mod bus;
mod decision;
mod ensemble;
mod perception;

use crate::EpiError;
use std::{error::Error, fmt};

pub use attention::{BackoffTree, QuadrantReading, QuadrantTree, Tally};
pub use bus::SignalBus;
pub use decision::{
    CostRouter, CounterfactualCandidate, CounterfactualPlanner, CounterfactualScore,
};
pub use ensemble::{
    CascadeReading, ElasticEnsemble, EnsembleReading, FastSlowCascade, KeyedPool, PeerAudit,
};
pub use perception::{ObjectSegmenter, ObjectUv, RelationTracker, Segmentation};

#[derive(Debug)]
pub enum PatternError {
    Epi(EpiError),
    InvalidGridWidth(usize),
    InputWidth { expected: usize, got: usize },
    PathLength { expected: usize, got: usize },
}
impl From<EpiError> for PatternError {
    fn from(error: EpiError) -> Self {
        Self::Epi(error)
    }
}

impl fmt::Display for PatternError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Epi(error) => error.fmt(f),
            Self::InvalidGridWidth(width) => {
                write!(
                    f,
                    "grid width must be a power of two greater than one: {width}"
                )
            }
            Self::InputWidth { expected, got } => {
                write!(f, "expected {expected} grid cells, got {got}")
            }
            Self::PathLength { expected, got } => {
                write!(f, "expected a path of {expected} keys, got {got}")
            }
        }
    }
}

impl Error for PatternError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Epi(error) => Some(error),
            _ => None,
        }
    }
}
