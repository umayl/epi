use crate::{Binding, Epi, EpiError, Observation, PD0Scratch};
use std::mem::size_of;

use super::{PatternError, QuadrantReading, QuadrantTree, SignalBus};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectUv {
    pub u: f64,
    pub v: f64,
}

/// Gives each object a local `(u, v)` coordinate and tracks pairwise relations: active pairs in a
/// popcount mask, and each pair's gap change since the previous frame for a relation Epi.
pub struct RelationTracker {
    model: Epi,
    relation_model: Option<Epi>,
    channels: usize,
    local_uvs: Vec<ObjectUv>,
    active_relation_bits: Vec<u64>,
    backward_deltas: Vec<f64>,
    previous: Vec<f64>,
    initialized: bool,
}

impl RelationTracker {
    /// Exact ordinal positions for a static frame. Each pair contributes one predecessor
    /// to the greater channel; equal signals share a rank.
    pub fn ordinal_positions<T: Ord>(signals: &[T]) -> Vec<usize> {
        let mut positions = vec![0; signals.len()];
        for i in 0..signals.len() {
            for j in i + 1..signals.len() {
                match signals[i].cmp(&signals[j]) {
                    std::cmp::Ordering::Less => positions[j] += 1,
                    std::cmp::Ordering::Greater => positions[i] += 1,
                    std::cmp::Ordering::Equal => {}
                }
            }
        }
        positions
    }

    pub fn new(channels: usize) -> Result<Self, EpiError> {
        let pair_count = channels
            .checked_mul(channels.saturating_sub(1))
            .and_then(|pairs| pairs.checked_div(2))
            .ok_or(EpiError::EmptyCandidates)?;
        let relation_model = if pair_count == 0 {
            None
        } else {
            Some(Epi::new(pair_count)?)
        };
        let side = (channels as f64).sqrt().ceil().max(1.0) as usize;
        let denominator = side.saturating_sub(1).max(1) as f64;
        let local_uvs = (0..channels)
            .map(|index| ObjectUv {
                u: (index % side) as f64 / denominator,
                v: (index / side) as f64 / denominator,
            })
            .collect();
        Ok(Self {
            model: Epi::new(channels)?,
            relation_model,
            channels,
            local_uvs,
            active_relation_bits: vec![0; pair_count.div_ceil(64)],
            backward_deltas: vec![0.0; pair_count],
            previous: vec![0.0; channels],
            initialized: false,
        })
    }

    pub fn observe(
        &mut self,
        bus: SignalBus<'_>,
        scratch: &mut PD0Scratch,
    ) -> Result<Observation, EpiError> {
        let signals = bus.signals();
        if signals.len() != self.channels {
            return Err(EpiError::Width {
                expected: self.channels,
                got: signals.len(),
            });
        }
        let observation = self.model.observe_with_scratch(signals, scratch)?;
        self.active_relation_bits.fill(0);

        let mut relation_index = 0;
        for i in 0..self.channels {
            for j in i + 1..self.channels {
                let delta = if self.initialized {
                    (signals[i] - signals[j]) - (self.previous[i] - self.previous[j])
                } else {
                    0.0
                };
                self.backward_deltas[relation_index] = delta;
                relation_index += 1;
            }
        }
        if let Some(model) = &mut self.relation_model {
            model.observe_with_scratch(&self.backward_deltas, scratch)?;
        }
        self.previous.copy_from_slice(signals);
        self.initialized = true;

        for (index, binding) in self.model.bindings().into_iter().enumerate() {
            if binding.gap_now.is_some_and(|gap| gap > 0.0) {
                self.active_relation_bits[index / 64] |= 1_u64 << (index % 64);
            }
        }
        Ok(observation)
    }

    pub fn bindings(&self) -> Vec<Binding> {
        self.model.bindings()
    }

    pub fn local_uvs(&self) -> &[ObjectUv] {
        &self.local_uvs
    }

    pub fn backward_deltas(&self) -> &[f64] {
        &self.backward_deltas
    }

    pub fn active_relation_bits(&self) -> &[u64] {
        &self.active_relation_bits
    }

    pub fn active_relation_count(&self) -> usize {
        self.active_relation_bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    pub fn model(&self) -> &Epi {
        &self.model
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.model.allocated_memory_bytes()
            + self
                .relation_model
                .as_ref()
                .map_or(0, Epi::allocated_memory_bytes)
            + self.local_uvs.capacity() * size_of::<ObjectUv>()
            + self.active_relation_bits.capacity() * size_of::<u64>()
            + self.backward_deltas.capacity() * size_of::<f64>()
            + self.previous.capacity() * size_of::<f64>()
    }
}

#[derive(Debug, PartialEq)]
pub struct Segmentation {
    pub reading: QuadrantReading,
    pub objects: Vec<Vec<usize>>,
    pub boundaries: Vec<usize>,
}

impl Segmentation {
    pub fn allocated_memory_bytes(&self) -> usize {
        self.objects.capacity() * size_of::<Vec<usize>>()
            + self
                .objects
                .iter()
                .map(|object| object.capacity() * size_of::<usize>())
                .sum::<usize>()
            + self.boundaries.capacity() * size_of::<usize>()
    }
}

struct BitPlane {
    width: usize,
    words_per_row: usize,
    words: Vec<u64>,
}

impl BitPlane {
    fn new(width: usize) -> Result<Self, PatternError> {
        let words_per_row = width.div_ceil(64);
        let words = width
            .checked_mul(words_per_row)
            .ok_or(PatternError::InvalidGridWidth(width))?;
        Ok(Self {
            width,
            words_per_row,
            words: vec![0; words],
        })
    }

    fn clear(&mut self) {
        self.words.fill(0);
    }

    fn set(&mut self, cell: usize) {
        let row = cell / self.width;
        let column = cell % self.width;
        let index = row * self.words_per_row + column / 64;
        self.words[index] |= 1_u64 << (column % 64);
    }

    fn unset(&mut self, cell: usize) {
        let row = cell / self.width;
        let column = cell % self.width;
        let index = row * self.words_per_row + column / 64;
        self.words[index] &= !(1_u64 << (column % 64));
    }

    fn contains(&self, cell: usize) -> bool {
        let row = cell / self.width;
        let column = cell % self.width;
        let index = row * self.words_per_row + column / 64;
        self.words[index] & (1_u64 << (column % 64)) != 0
    }

    fn first_set(&self) -> Option<usize> {
        self.words.iter().enumerate().find_map(|(index, word)| {
            if *word == 0 {
                return None;
            }
            let row = index / self.words_per_row;
            let word_column = index % self.words_per_row;
            Some(row * self.width + word_column * 64 + word.trailing_zeros() as usize)
        })
    }

    fn is_empty(&self) -> bool {
        self.words.iter().all(|word| *word == 0)
    }

    fn neighbors_into(&self, output: &mut Self, diagonal: bool) {
        output.clear();
        let vertical = |index: usize, row: usize| {
            let mut cells = 0;
            if row > 0 {
                cells |= self.words[index - self.words_per_row];
            }
            if row + 1 < self.width {
                cells |= self.words[index + self.words_per_row];
            }
            cells
        };
        for row in 0..self.width {
            for word_column in 0..self.words_per_row {
                let index = row * self.words_per_row + word_column;
                let across =
                    |index| self.words[index] | if diagonal { vertical(index, row) } else { 0 };
                let current = across(index);
                let east_carry = if word_column == 0 {
                    0
                } else {
                    across(index - 1) >> 63
                };
                let west_carry = if word_column + 1 == self.words_per_row {
                    0
                } else {
                    across(index + 1) << 63
                };
                let mut neighbors = (current << 1)
                    | east_carry
                    | (current >> 1)
                    | west_carry
                    | vertical(index, row);
                if word_column + 1 == self.words_per_row && self.width % 64 != 0 {
                    neighbors &= (1_u64 << (self.width % 64)) - 1;
                }
                output.words[index] = neighbors;
            }
        }
    }

    fn cells(&self, output: &mut Vec<usize>) {
        output.clear();
        for (word_index, &word) in self.words.iter().enumerate() {
            let row = word_index / self.words_per_row;
            let word_column = word_index % self.words_per_row;
            let mut pending = word;
            while pending != 0 {
                let bit = pending.trailing_zeros() as usize;
                let column = word_column * 64 + bit;
                if column < self.width {
                    output.push(row * self.width + column);
                }
                pending &= pending - 1;
            }
        }
    }

    fn bytes(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
    }
}

struct FloodFill {
    remaining: BitPlane,
    matching: BitPlane,
    frontier: BitPlane,
    expanded: BitPlane,
    component: BitPlane,
    blocked: BitPlane,
    component_cells: Vec<usize>,
}

impl FloodFill {
    fn new(width: usize) -> Result<Self, PatternError> {
        Ok(Self {
            remaining: BitPlane::new(width)?,
            matching: BitPlane::new(width)?,
            frontier: BitPlane::new(width)?,
            expanded: BitPlane::new(width)?,
            component: BitPlane::new(width)?,
            blocked: BitPlane::new(width)?,
            component_cells: Vec::with_capacity(width * width),
        })
    }

    fn bytes(&self) -> usize {
        self.remaining.bytes()
            + self.matching.bytes()
            + self.frontier.bytes()
            + self.expanded.bytes()
            + self.component.bytes()
            + self.blocked.bytes()
            + self.component_cells.capacity() * size_of::<usize>()
    }
}

/// Segments a square grid into objects: a lazy QuadrantTree marks isolated contrast cells, and a
/// bit-plane flood fill groups the remaining connected cells of equal value.
pub struct ObjectSegmenter {
    width: usize,
    pyramid: Option<QuadrantTree>,
    isolated: Vec<usize>,
    flood: FloodFill,
}

impl ObjectSegmenter {
    pub fn new(width: usize) -> Result<Self, PatternError> {
        Self::with_pruning(width, true)
    }

    /// With pruning disabled, segmentation preserves every nonzero cell.
    pub fn with_pruning(width: usize, prune: bool) -> Result<Self, PatternError> {
        if width == 0 {
            return Err(PatternError::InvalidGridWidth(width));
        }
        let cells = width
            .checked_mul(width)
            .ok_or(PatternError::InvalidGridWidth(width))?;
        Ok(Self {
            width,
            pyramid: if prune {
                Some(QuadrantTree::new(width)?)
            } else {
                None
            },
            isolated: Vec::with_capacity(if prune { cells } else { 0 }),
            flood: FloodFill::new(width)?,
        })
    }

    pub fn observe(&mut self, values: &[f64]) -> Result<Segmentation, PatternError> {
        let (reading, objects) = self.components(values, false)?;
        let mut boundaries = self.isolated.clone();
        for row in 0..self.width {
            for column in 0..self.width {
                let cell = row * self.width + column;
                if values[cell] == 0.0 {
                    continue;
                }
                if (column + 1 < self.width && values[cell].to_bits() != values[cell + 1].to_bits())
                    || (row + 1 < self.width
                        && values[cell].to_bits() != values[cell + self.width].to_bits())
                {
                    boundaries.push(cell);
                }
            }
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        Ok(Segmentation {
            reading,
            objects,
            boundaries,
        })
    }

    /// Read connected objects without computing boundary diagnostics.
    pub fn components(
        &mut self,
        values: &[f64],
        diagonal: bool,
    ) -> Result<(QuadrantReading, Vec<Vec<usize>>), PatternError> {
        let expected = self.width * self.width;
        if values.len() != expected {
            return Err(PatternError::InputWidth {
                expected,
                got: values.len(),
            });
        }
        let reading = if let Some(tree) = &mut self.pyramid {
            tree.scan(values, &mut self.isolated)?
        } else {
            QuadrantReading {
                isolated_cells: 0,
                active_branches: 0,
            }
        };
        self.flood.blocked.clear();
        for &cell in &self.isolated {
            self.flood.blocked.set(cell);
        }
        self.flood.remaining.clear();
        for (cell, value) in values.iter().enumerate() {
            if *value != 0.0 && !self.flood.blocked_contains(cell) {
                self.flood.remaining.set(cell);
            }
        }

        let mut objects = Vec::new();
        while let Some(seed) = self.flood.remaining.first_set() {
            let color = values[seed].to_bits();
            self.flood.matching.clear();
            for (cell, value) in values.iter().enumerate() {
                if value.to_bits() == color && !self.flood.blocked_contains(cell) {
                    self.flood.matching.set(cell);
                }
            }
            self.flood.frontier.clear();
            self.flood.frontier.set(seed);
            self.flood.component.clear();
            self.flood.component.set(seed);
            self.flood.remaining.unset(seed);

            while !self.flood.frontier.is_empty() {
                self.flood
                    .frontier
                    .neighbors_into(&mut self.flood.expanded, diagonal);
                for index in 0..self.flood.remaining.words.len() {
                    let next = self.flood.expanded.words[index]
                        & self.flood.matching.words[index]
                        & self.flood.remaining.words[index];
                    self.flood.expanded.words[index] = next;
                    self.flood.remaining.words[index] &= !next;
                    self.flood.component.words[index] |= next;
                }
                std::mem::swap(&mut self.flood.frontier, &mut self.flood.expanded);
            }
            self.flood.component.cells(&mut self.flood.component_cells);
            objects.push(self.flood.component_cells.clone());
        }

        Ok((reading, objects))
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.pyramid
            .as_ref()
            .map_or(0, QuadrantTree::allocated_memory_bytes)
            + self.isolated.capacity() * size_of::<usize>()
            + self.flood.bytes()
    }
}

impl FloodFill {
    fn blocked_contains(&self, cell: usize) -> bool {
        self.blocked.contains(cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_components_include_diagonal_neighbors_only_when_requested() {
        let mut segmenter = ObjectSegmenter::with_pruning(3, false).unwrap();
        let values = [1., 0., 0., 0., 1., 0., 0., 0., 2.];
        let (_, edges) = segmenter.components(&values, false).unwrap();
        let (reading, corners) = segmenter.components(&values, true).unwrap();
        assert_eq!(edges, vec![vec![0], vec![4], vec![8]]);
        assert_eq!(corners, vec![vec![0, 4], vec![8]]);
        assert_eq!(reading.isolated_cells, 0);
    }

    #[test]
    fn bitwise_neighbors_cross_words_without_wrapping_rows() {
        let mut frontier = BitPlane::new(128).unwrap();
        let mut neighbors = BitPlane::new(128).unwrap();
        frontier.set(63);
        frontier.neighbors_into(&mut neighbors, false);
        assert!(neighbors.contains(62));
        assert!(neighbors.contains(64));
        assert!(neighbors.contains(191));

        frontier.clear();
        frontier.set(127);
        frontier.neighbors_into(&mut neighbors, false);
        assert!(neighbors.contains(126));
        assert!(neighbors.contains(255));
        assert!(!neighbors.contains(128));
    }
}
