**Author:** umayl<br>
**Date:** 2026-12-19

# Epi

I wanted a system that could question its own sensors. The difficulty is that
any signal used to check a sensor is another reading the system has to trust.

Epi starts with a smaller question: **which relationships between the readings
have held up?** A channel can move a long way without losing trust if the others
move with it. A channel that stays perfectly still can lose trust for the same
reason.

- **Memory.** [`pd0`](https://github.com/umayl/pd0) retains scalar history through
  conserved integer mass. An established peak can resist transient evidence.
- **Trust.** Epi forecasts signals and the gaps between them. The trust set follows
  from those forecasts without labels identifying honest channels.
- **Reorganization.** When settling takes more than one pass, Epi records that
  event. A composition can use the event to open a finer view, call another peer
  or spend more work checking a decision.

No neural weights or pretraining are required. That does not make the system
parameter-free. Lattice resolution, the median split and the way a composition
uses its observations are design choices. An actor also needs feedback about
the outcomes of its actions.

## I. The primitive

### I.A. One observation

```rust
use epi::Epi;

fn main() -> Result<(), epi::EpiError> {
    let mut model = Epi::new(3)?;
    for frame in [[10., 10., 10.], [11., 11., 10.], [12., 12., 10.]] {
        let reading = model.observe(&frame)?;
        println!("{:?} -> {:?}", reading.trusted, reading.fused);
    }
    Ok(())
}
```

With binding enabled, the [observation loop](src/lib.rs) updates a pair when
either endpoint changes. The pair probe receives the raw absolute gap, so the
channels must use comparable units. Let `g(i,j)` be its post-update forecast:

```text
score(i) = median of g(i,j) over j != i
cutoff   = median of the channel scores
trusted  = channels with score(i) <= cutoff
fused    = median of their current readings
```

Ties stay in. The returned `world_forecast` precedes the update; `fused` describes
the current frame. A separate probe observes the world's normalized forecast miss.
The [tests](tests/) exercise replay, input validation and the distinction between
forecast and observation.

**Trust is relative.** A coordinated majority can agree and still be wrong.
Even when everyone is honest, seven distinct scores exclude three channels.
This is a fusion policy, not a fault alarm.

### I.B. What it costs

For `m` bound channels there are `m(m-1)/2` pair probes in addition to the
individual and shared probes. At side 16, **4,096 bytes** describes just the
mass and receptivity arrays of one lattice. It is not the size of an Epi instance.
`allocated_memory_bytes()` estimates logical storage, not process RSS.

`observe_with_scratch` and `record_outcome_with_scratch` reuse a caller's
`PD0Scratch` sequentially. `preallocate_bytes` and `preallocate_full` reserve
space rather than cap growth. The default path is CPU-only and sequential.
The optional `parallel` feature steps channel and pair probes on Rayon workers
when a frame moves more of them than there are threads; the results are
bit-identical to the sequential path.
`pair_bindings()` streams pair diagnostics in construction order without
allocating or sorting; `bindings()` retains its original sorted result.

### I.C. Where the speed comes from

Profiles of the five core experiments put 97–99% of the CPU time inside
`pd0` lattices; Epi's own bookkeeping takes the rest. So the design avoids
running lattices it does not need, makes each one cheap and runs independent
ones side by side. All five experiments reproduce their frozen reports
byte for byte, including the reference versions.

1. **Inside a lattice.** `pd0` keeps mass, pressure, receptivity and flags in
   separate contiguous arrays. Settling candidates are one bit per cell:
   counting trailing zeros finds the next cell and `bits &= bits - 1` clears
   it. Empty cells and full anchors are ruled out for the whole event.
2. **Across probes.** Every probe of an Epi lives in one structure of arrays
   (lattices, running bounds and last forecasts) sharing one scratch buffer.
   A pair probe runs only when an endpoint moved ([IV.A](#iva-how-many-pairs-step)).
   A changed gap sets its two channels in a 64-bit dirty mask, and ranking
   recomputes only those rows. Fusion walks the trusted mask the same way.
   Each key caches its risk ceiling when an outcome arrives, so `choose`
   reads two numbers per candidate.
3. **Across cores.** Lattices share no state, and concurrent work never
   shares a scratch buffer. With `--features parallel`, a wide frame's
   probes run on Rayon workers before the bookkeeping is applied in pair
   order. The experiments pull independent seeds from a shared counter
   and fold the results back in seed order. With `parallel`, seeds and
   probes share one Rayon pool. If there is at least one seed per worker,
   each seed steps its probes sequentially. Smaller batches can also
   split wide frames across the pool.

**Benchmark CPU: Intel Core i5-8400T** (6 cores, 6 threads, 1.70 GHz base).
Median wall times on Windows, excluding compilation. The core experiments
used seed workers only; the last row adds probe parallelism in 0.5.1
([full benchmarks](CHANGELOG.md)).

| Workload | 0.5.0 | 0.5.1 | Speedup |
|---|---:|---:|---:|
| 01 Sabotaged sensors | 26.3 s | 3.9 s | 6.8× |
| 02 Scrambled room | 194.3 s | 35.3 s | 5.5× |
| 03 Oracle router | 26.4 s | 3.9 s | 6.8× |
| Flat 256-channel Epi, `parallel` | 4.92 s | 1.24 s | 4.0× |

Total CPU time across the five experiments fell by about a third, almost
all of it in `pd0`. The larger wall-time gains came from running independent
seeds on cores that used to sit idle.

## II. Compositional patterns

The [pattern modules](src/patterns/mod.rs) expose the following building blocks.
The examples compare specific workloads; none implies a universal speedup.

| Pattern | What it changes | Example or test |
|---|---|---|
| `SignalBus` | Peers borrow the same frame rather than copying it. | [Pointer identity](tests/patterns.rs) |
| `CounterfactualPlanner` | Score alternatives on cloned state without committing them. | [Preview isolation](tests/patterns.rs) |
| `CostRouter` | Record realized cost as a negative outcome. | [Routing](examples/pattern_02_cost_router.rs) |
| `FastSlowCascade` | Send selected summaries to a slower observer. | [Cascade](examples/pattern_03_fast_slow_cascade.rs) |
| `PeerAudit` | Audit published forecasts without reading peer internals. | [Quarantine and recovery](examples/pattern_04_peer_audit.rs) |
| `ElasticEnsemble` | Materialize reserve peers on demand and retire them after calm. | [Reserve seats](examples/pattern_05_elastic_ensemble.rs) |
| `KeyedPool` | Give unrelated keys independent histories. | [Four symbols](examples/pattern_06_keyed_pool.rs) |
| `QuadrantTree` | Subdivide a spatial region on contrast and collapse it after calm. | [Quadrants](examples/pattern_01_quadrants.rs) |
| `BackoffTree` | Share a forecast across sparse categorical paths. | [Cold leaves](examples/pattern_09_backoff_tree.rs) |
| `ObjectSegmenter` | Group equal nonzero cells by connectivity, with optional spatial pruning. | [Segmentation](examples/pattern_07_object_segmenter.rs) |
| `RelationTracker` | Track local coordinates, active pairs and changes in pairwise gaps. | [Relations](examples/pattern_08_relation_tracker.rs) |

## III. Evidence and limits

### III.A. Core experiments

The linked reports identify the original versions. They are historical results,
not fresh timings for this checkout. [Reduced replay tests](tests/examples.rs)
repeat the runs and, for `01`–`04`, scramble scoring truth to check that decision
fingerprints stay fixed.

| Report | What the control shows |
|---|---|
| [01 Sensors](results/01_sabotaged_sensors.txt) | Binding reduced post-fault RMSE by 0.781 against binding off; it also excluded honest readings before onset. |
| [02 Room](results/02_scrambled_room.txt) | Precision@24 was 0.837 against 0.200 chance and 0.844 for Pearson. |
| [03 Router](results/03_oracle_router.txt) | Risk avoided 6.14 burst routings on average, but mean absolute error rose from 3.69 to 7.07 versus value alone. |
| [04 MiniChess](results/04_minichess.txt) | Co-change recovery beat chance. The proposed reorganization jump at the regime switch was not supported. |
| [05 Council](results/05_epi_council.txt) | The rogue feed was quarantined on 95.7% of compromised checks. That did not give the council the best post-shock material score. |

## IV. Formal proofs

These results follow from the [observation rules](src/lib.rs) with binding
enabled. They assume exact arithmetic on finite values, not machine-checked
correctness of the Rust implementation.

### IV.A. How many pairs step?

**Claim.** If $d$ of $n$ channels change, exactly $d(2n-d-1)/2$ pair probes
step. Count every channel as changed on the first frame.

**Proof.** There are $n(n-1)$ ordered pairs of distinct channels. Each binding
occurs in two orders, so there are $n(n-1)/2$ bindings. A pair skips the
update exactly when both endpoints belong to the $n-d$ unchanged channels.
Subtracting those pairs gives

$$
\frac{n(n-1)}{2} - \frac{(n-d)(n-d-1)}{2} = \frac{d(2n-d-1)}{2}.
$$

One changed channel therefore costs $n-1$ pair steps, even though the loop
still visits every pair.

### IV.B. The size of the trust set

**Claim.** For $n \ge 2$ channels, the trust set $T$ contains at least
$\lceil n/2 \rceil$ channels. Equality holds when the scores are distinct.

**Proof.** Order the scores $s_1 \le \cdots \le s_n$. Epi keeps every score
at or below the median. For $n=2k+1$, the cutoff is $s_{k+1}$, retaining at
least the first $k+1$ scores. For $n=2k$, the cutoff is
$(s_k+s_{k+1})/2$, retaining at least the first $k$. In either case, an
additional score can enter only through a tie at the cutoff.

### IV.C. A bound on the fused reading

**Claim.** Let $b$ of the $n$ current readings lie outside $[L,U]$. If
$2b < \lceil n/2 \rceil$, the fused reading lies in $[L,U]$, even if Epi
trusts every outlier.

**Proof.** Write $m=|T|$. By IV.B, $2b < \lceil n/2 \rceil \le m$, so
strictly fewer than half of the trusted readings can fall outside the
interval. If $m=2k+1$, at most $k$ readings lie on either side, placing
rank $k+1$ inside. If $m=2k$, at most $k-1$ lie on either side, placing
both ranks $k$ and $k+1$ inside. Their mean is inside as well.

The strict inequality matters. With seven channels, four may be trusted.
If their readings are $0,0,M,M$ for $M>0$, fusion returns $M/2$ even if
the other three readings are zero. The size bound alone cannot rule this out.

## V. Reproduce

Cargo fetches `pd0` at the revision pinned in [Cargo.toml](Cargo.toml).

```sh
cargo test --release
cargo test --release --features ablation
cargo test --release --features "ablation parallel"
cargo clippy --all-targets --features "ablation parallel" -- -D warnings
cargo run --release --example pattern_07_object_segmenter
cargo run --release --features ablation --example 01_sabotaged_sensors -- --verify
```

The `ablation` feature enables the original controlled examples. `--verify`
compares the entire report, including its header, with the frozen bytes.
The header identifies the original experiment. The running versions, wall
time and largest end-of-seed `allocated_memory_bytes()` go to stderr.
Repeat with the other four [examples](examples/) and with
`--features "ablation parallel"` to check both execution paths.

## Conclusion

The useful distinction is between agreement and evidence. A forecast tells the
system where to look. A separate check, a later outcome or an independent
reference is still needed to say whether that choice helped.

## Acknowledgements

Epi builds on [`pd0`](https://github.com/umayl/pd0). The original controls and
negative results are preserved in [results](results/).
