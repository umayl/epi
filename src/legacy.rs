use super::{size_of, BTreeMap, Epi, Probe, Pulse};

// The frozen council report measures the v0.3 layout, including the growth
// policy of its push-built pair vector. No legacy probes are constructed.
type Pair = (usize, usize, Option<Probe>, f64, u64);
type Key = (Probe, Probe, u64);
type Agent = (
    usize,
    bool,
    bool,
    bool,
    Vec<Probe>,
    Vec<Pair>,
    Option<Vec<f64>>,
    Vec<bool>,
    Probe,
    Probe,
    Probe,
    Option<f64>,
    BTreeMap<u64, Key>,
    Pulse,
);

impl Epi {
    /// Comparable v0.3 logical bytes with every pair materialized.
    /// Use [`Self::allocated_memory_bytes`] to measure the current layout.
    pub fn memory_bytes(&self) -> usize {
        self.v03_bytes(false)
    }

    /// v0.3 `Vec::clone` copied live entries, not spare capacity.
    #[cfg(feature = "ablation")]
    pub fn preview_memory_bytes(&self) -> usize {
        self.v03_bytes(true)
    }

    fn v03_bytes(&self, preview: bool) -> usize {
        let n = self.channels();
        let pairs = self.pair_count();
        let capacity = |len: usize| {
            if preview || len == 0 {
                len
            } else {
                len.next_power_of_two().max(4)
            }
        };
        let lattices = n + 3 + pairs + 2 * self.keys.len();
        size_of::<Agent>()
            + capacity(n) * size_of::<Probe>()
            + n * size_of::<bool>()
            + capacity(pairs) * size_of::<Pair>()
            + self.prev_x.len() * size_of::<f64>()
            + self.keys.len() * (size_of::<u64>() + size_of::<Key>())
            + lattices * self.pool.lattice_bytes()
    }
}
