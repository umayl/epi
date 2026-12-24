use crate::{Epi, EpiError, PD0Scratch};
use std::collections::BTreeMap;
use std::mem::size_of;

use super::PatternError;

const BRANCHES: usize = 4;
const CALM_WINDOW: usize = BRANCHES;

#[derive(Clone, Copy)]
struct Region {
    first: usize,
    width: usize,
}

impl Region {
    fn quadrant(self, index: usize, stride: usize) -> Self {
        let width = self.width / 2;
        Self {
            first: self.first + width * ((index / 2) * stride + index % 2),
            width,
        }
    }

    fn summarize(self, values: &[f64], stride: usize, work: &mut Vec<f64>) -> (f64, f64) {
        work.clear();
        for row in 0..self.width {
            let start = self.first + row * stride;
            work.extend_from_slice(&values[start..start + self.width]);
        }
        work.sort_unstable_by(f64::total_cmp);
        let middle = work.len() / 2;
        let median = (work[(work.len() - 1) / 2] + work[middle]) / 2.0;
        (median, work[work.len() - 1] - work[0])
    }
}

struct Branch {
    area: Region,
    model: Epi,
    children: [Option<Box<Branch>>; BRANCHES],
    calm: [usize; BRANCHES],
}

impl Branch {
    fn new(area: Region) -> Result<Self, EpiError> {
        Ok(Self {
            area,
            model: Epi::new(BRANCHES)?,
            children: std::array::from_fn(|_| None),
            calm: [0; BRANCHES],
        })
    }

    fn bytes(&self) -> usize {
        self.model.allocated_memory_bytes()
            + self
                .children
                .iter()
                .flatten()
                .map(|child| child.bytes())
                .sum::<usize>()
    }

    fn active_branches(&self) -> usize {
        self.children
            .iter()
            .flatten()
            .map(|child| 1 + child.active_branches())
            .sum()
    }

    fn scan(
        &mut self,
        values: &[f64],
        stride: usize,
        work: &mut Vec<f64>,
        isolated: &mut Vec<usize>,
        scratch: &mut PD0Scratch,
    ) -> Result<(), EpiError> {
        let areas: [_; BRANCHES] = std::array::from_fn(|index| self.area.quadrant(index, stride));
        let stats = areas.map(|area| area.summarize(values, stride, work));
        let levels = stats.map(|(level, _)| level);
        let reading = self.model.observe_with_scratch(&levels, scratch)?;
        let center = reading
            .fused
            .expect("a four-channel quadrant has a fused reading");
        let damage = stats.map(|(level, spread)| spread + (level - center).abs());
        let mut sorted = damage;
        sorted.sort_unstable_by(f64::total_cmp);
        let typical = (sorted[1] + sorted[2]) / 2.0;

        for index in 0..BRANCHES {
            let before = self.model.pulse().risk.reorganized;
            self.model
                .record_outcome_with_scratch(index as u64, -damage[index], scratch)?;
            let spike = self.model.pulse().risk.reorganized > before;
            let excess = damage[index] > typical;
            if areas[index].width == 1 {
                if excess && !reading.trusted[index] {
                    isolated.push(areas[index].first);
                }
                continue;
            }
            if excess {
                self.calm[index] = 0;
                if spike && self.children[index].is_none() {
                    self.children[index] = Some(Box::new(Self::new(areas[index])?));
                }
            } else if self.children[index].is_some() {
                self.calm[index] += 1;
                if self.calm[index] == CALM_WINDOW {
                    self.children[index] = None;
                }
            }
            if let Some(child) = &mut self.children[index] {
                child.scan(values, stride, work, isolated, scratch)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuadrantReading {
    pub isolated_cells: usize,
    pub active_branches: usize,
}

/// Spatial attention over a square grid: a quadrant whose damage (spread plus distance from the
/// fused level) exceeds the median gets a child Epi on a risk reorganization, and loses it after
/// a calm window.
pub struct QuadrantTree {
    width: usize,
    root: Branch,
    work: Vec<f64>,
    scratch: PD0Scratch,
}

impl QuadrantTree {
    pub fn new(width: usize) -> Result<Self, PatternError> {
        if width <= 1 || !width.is_power_of_two() {
            return Err(PatternError::InvalidGridWidth(width));
        }
        let cells = width
            .checked_mul(width)
            .ok_or(PatternError::InvalidGridWidth(width))?;
        Ok(Self {
            width,
            root: Branch::new(Region { first: 0, width })?,
            work: Vec::with_capacity(cells / BRANCHES),
            scratch: PD0Scratch::default(),
        })
    }

    pub fn scan(
        &mut self,
        values: &[f64],
        isolated: &mut Vec<usize>,
    ) -> Result<QuadrantReading, PatternError> {
        let expected = self.width * self.width;
        if values.len() != expected {
            return Err(PatternError::InputWidth {
                expected,
                got: values.len(),
            });
        }
        isolated.clear();
        self.root.scan(
            values,
            self.width,
            &mut self.work,
            isolated,
            &mut self.scratch,
        )?;
        Ok(QuadrantReading {
            isolated_cells: isolated.len(),
            active_branches: self.active_branches(),
        })
    }

    pub fn active_branches(&self) -> usize {
        self.root.active_branches()
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        self.root.bytes() + self.work.capacity() * size_of::<f64>() + self.scratch.allocated_bytes()
    }
}

/// Trials and successes recorded for one key or directory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub trials: u32,
    pub successes: u32,
}

impl Tally {
    pub fn rate(self) -> Option<f64> {
        (self.trials > 0).then(|| f64::from(self.successes) / f64::from(self.trials))
    }

    fn add(&mut self, success: bool) {
        self.trials += 1;
        self.successes += u32::from(success);
    }
}

/// Running sums of the success rates filed in a directory, for their spread.
#[derive(Clone, Copy, Default)]
struct Spread {
    count: u32,
    sum: f64,
    squares: f64,
}

impl Spread {
    fn replace(&mut self, old: Option<f64>, new: Option<f64>) {
        if let Some(old) = old {
            self.count -= 1;
            self.sum -= old;
            self.squares -= old * old;
        }
        if let Some(new) = new {
            self.count += 1;
            self.sum += new;
            self.squares += new * new;
        }
    }

    fn value(self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }
        let count = f64::from(self.count);
        let mean = self.sum / count;
        (self.squares / count - mean * mean).max(0.0).sqrt()
    }
}

type Outcome<'a> = (&'a [u64], bool);

#[derive(Clone, Default)]
struct Directory {
    tally: Tally,
    spread: Spread,
    children: BTreeMap<u64, Directory>,
    leaves: BTreeMap<u64, Tally>,
    watch: Option<Box<Epi>>,
    calm: usize,
}

impl Directory {
    fn watched() -> Result<Self, EpiError> {
        Ok(Self {
            watch: Some(Box::new(Epi::new(1)?)),
            ..Self::default()
        })
    }

    /// How badly the directory's own tally describes it: its spread plus its distance from the
    /// parent's rate, as a quadrant's damage is its spread plus its distance from the fused level.
    fn damage(&self, center: f64) -> f64 {
        self.spread.value() + (self.tally.rate().unwrap_or(center) - center).abs()
    }

    /// Files one batch below this directory at `level`, as a QuadrantTree branch takes one scan:
    /// each child is judged once, on the share of its outcomes that succeeded.
    fn file(
        &mut self,
        outcomes: &[Outcome<'_>],
        level: usize,
        depth: usize,
    ) -> Result<(), EpiError> {
        if level == depth {
            for &(path, success) in outcomes {
                let leaf = self.leaves.entry(path[depth]).or_default();
                let old = leaf.rate();
                leaf.add(success);
                self.spread.replace(old, leaf.rate());
            }
            return Ok(());
        }
        let mut groups: BTreeMap<u64, Vec<Outcome<'_>>> = BTreeMap::new();
        for &outcome in outcomes {
            groups.entry(outcome.0[level]).or_default().push(outcome);
        }
        let mut judged = Vec::with_capacity(groups.len());
        for (key, group) in groups {
            let successes = group.iter().filter(|(_, success)| *success).count();
            let spike = match self.watch.as_mut() {
                Some(watch) => {
                    let before = watch.pulse().risk.reorganized;
                    watch.record_outcome(key, successes as f64 / group.len() as f64)?;
                    watch.pulse().risk.reorganized > before
                }
                None => false,
            };
            let child = self.children.entry(key).or_default();
            let old = child.tally.rate();
            child.tally.trials += group.len() as u32;
            child.tally.successes += successes as u32;
            let new = child.tally.rate();
            child.file(&group, level + 1, depth)?;
            self.spread.replace(old, new);
            judged.push((key, spike));
        }
        if level + 1 == depth {
            // These children file leaves, and every leaf keeps its own tally: nothing to watch.
            return Ok(());
        }
        let center = self.tally.rate().unwrap_or(0.0);
        let mut damages: Vec<f64> = self.children.values().map(|d| d.damage(center)).collect();
        damages.sort_unstable_by(f64::total_cmp);
        let typical = (damages[(damages.len() - 1) / 2] + damages[damages.len() / 2]) / 2.0;
        for (key, spike) in judged {
            let child = self.children.get_mut(&key).expect("filed above");
            if child.damage(center) > typical {
                child.calm = 0;
                if spike && child.watch.is_none() {
                    child.watch = Self::watched()?.watch;
                }
            } else if child.watch.is_some() {
                // Calm for as many batches as it has children to watch.
                child.calm += 1;
                if child.calm >= child.children.len() {
                    child.watch = None;
                    child.calm = 0;
                }
            }
        }
        Ok(())
    }

    /// The deepest watching Epi's forecast for the directory at the end of `path`.
    fn forecast(&self, path: &[u64]) -> Option<f64> {
        let (&key, rest) = path.split_first()?;
        let own = self
            .watch
            .as_ref()
            .and_then(|watch| watch.value(key).ok().flatten());
        let deeper = self
            .children
            .get(&key)
            .and_then(|child| child.forecast(rest));
        deeper.or(own).map(|value| value.clamp(0.0, 1.0))
    }

    fn count(&self) -> (usize, usize) {
        self.children
            .values()
            .map(Directory::count)
            .fold((1, usize::from(self.watch.is_some())), |a, b| {
                (a.0 + b.0, a.1 + b.1)
            })
    }

    fn bytes(&self) -> usize {
        self.watch
            .as_ref()
            .map_or(0, |watch| watch.allocated_memory_bytes())
            + self.leaves.len() * (size_of::<u64>() + size_of::<Tally>())
            + self
                .children
                .values()
                .map(|child| size_of::<u64>() + size_of::<Directory>() + child.bytes())
                .sum::<usize>()
    }
}

/// Categorical attention: success rates for sparse keys filed under a fixed hierarchy of
/// directories. Every directory keeps plain tallies; an Epi watches a directory's children only
/// once their damage exceeds the median and its risk reorganized, and lets go after a calm window.
/// A key's estimate is its own record plus one trial borrowed from the deepest watching Epi's
/// forecast for its directory, so a new key starts from what its relatives have shown.
#[derive(Clone)]
pub struct BackoffTree {
    depth: usize,
    root: Directory,
}

impl BackoffTree {
    /// `depth` directory levels; every path is `depth` directory keys followed by a leaf key.
    pub fn new(depth: usize) -> Result<Self, PatternError> {
        Ok(Self {
            depth,
            root: Directory::watched()?,
        })
    }

    fn check(&self, path: &[u64]) -> Result<(), PatternError> {
        if path.len() == self.depth + 1 {
            Ok(())
        } else {
            Err(PatternError::PathLength {
                expected: self.depth + 1,
                got: path.len(),
            })
        }
    }

    /// Records one batch of outcomes; each directory is judged once per batch.
    pub fn record(&mut self, outcomes: &[(&[u64], bool)]) -> Result<(), PatternError> {
        for (path, _) in outcomes {
            self.check(path)?;
        }
        if outcomes.is_empty() {
            return Ok(());
        }
        self.root.tally.trials += outcomes.len() as u32;
        self.root.tally.successes += outcomes.iter().filter(|(_, success)| *success).count() as u32;
        self.root.file(outcomes, 0, self.depth)?;
        Ok(())
    }

    /// The leaf's own tally, empty if it was never recorded.
    pub fn tally(&self, path: &[u64]) -> Result<Tally, PatternError> {
        self.check(path)?;
        let mut directory = &self.root;
        for key in &path[..self.depth] {
            match directory.children.get(key) {
                Some(child) => directory = child,
                None => return Ok(Tally::default()),
            }
        }
        Ok(directory
            .leaves
            .get(&path[self.depth])
            .copied()
            .unwrap_or_default())
    }

    /// The overall success rate, if anything was recorded.
    pub fn rate(&self) -> Option<f64> {
        self.root.tally.rate()
    }

    /// The leaf's success rate backed off to its directory: `(successes + prior) / (trials + 1)`,
    /// where the prior is the deepest watching Epi's forecast, else the overall rate, else zero.
    pub fn estimate(&self, path: &[u64]) -> Result<f64, PatternError> {
        let tally = self.tally(path)?;
        let prior = self
            .root
            .forecast(&path[..self.depth])
            .or(self.rate())
            .unwrap_or(0.0);
        Ok((f64::from(tally.successes) + prior) / (f64::from(tally.trials) + 1.0))
    }

    /// Directories, including the root.
    pub fn directories(&self) -> usize {
        self.root.count().0
    }

    /// Directories currently watched by an Epi.
    pub fn watchers(&self) -> usize {
        self.root.count().1
    }

    pub fn allocated_memory_bytes(&self) -> usize {
        size_of::<Directory>() + self.root.bytes()
    }
}
