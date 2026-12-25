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

### III.B. Who speaks next?

**The voice helped. Agreement between forecasts did not.** In the
[Map Task replay](results/maptask.txt), 128 unscripted route-giving dialogues
provided 32,518 decisions. At the end of a run of timed words followed by
annotated silence or noise, with the other speaker idle, predict whose next
word starts first. Skip simultaneous or missing answers. The boundary is
supplied, not detected. A response may be a brief acknowledgment rather than
a transfer of the floor.

- **Online.** Reset per speaker per dialogue. Each peer predicts a switch from
  the exact final word (`W`), word and run duration (`T`), time since the
  partner's last run and its length (`P`), or the two microphones over the
  final word (`A` own, `B` other). Levels use the speaker's median over
  earlier decisions. Audio uses mean square power, first-difference power
  divided by signal power, and whether each rose between word halves.
  A context borrows one trial from the speaker's prior switch rate
  `(switches + 0.5) / (trials + 1)`. The next onset updates the counts.
  On identical `WTP` forecasts, the mean beat Epi fusion in 117/128
  dialogues (mean Brier loss 0.21161 vs 0.21759; lower is better).
- **Controls.** `TP` counts joint contexts; `T+P` averages forecasts.
  `lag` uses the preceding partner observation. `rot`, `no_P` and `no_AB`
  shift the indicated features by half a series offline. `leader` selects
  the lowest cumulative loss, `router` uses `CostRouter` with the same
  observed costs. `pulse5` runs `WTP` every time and `WTPAB` only on binding
  reorganization. That took 6,826 of 8,633 full calls but more replay time
  than always running five peers. `spaced5` distributes the same calls
  evenly using the final count. Timing excludes feature and peer creation.
- **Transfer.** A separate linear model holds out each four-person group,
  fitting within word and task role (role alone for unseen words), then
  clipping to probabilities. `x:` uses all dialogues, `s:` the stereo
  subset, `w:` every eligible word ending in that subset without requiring
  a pause. `paired` and `joint` add cross-speaker products. `clock` adds
  log durations to timing indicators. With the same clock controls,
  acoustic levels relative to prior medians and half-word changes reduced
  loss from 0.19910 to 0.19655. Replacing medians with scalar Epi forecasts
  gave 0.19794. `rank:` compares opposite outcomes for the same word and
  speaker within a dialogue. Scores average dialogues equally; repeated
  words and pairs are not independent. These are exploratory predictions,
  not evidence of intent, autonomic state or a universal speaker baseline.
- **The map itself.** A `pd0` lattice is a 2D sheet over one input
  coordinate, so each own-voice measurement gets its own 16×16 map, reset
  per speaker per dialogue. `scalar` adds each map's position and miss to
  `median`. `map` adds its pre-update anchor hit, moat hit and reorganization
  (`settle > 1`). `map_rot` shifts that structure within the speaker,
  keeping the cold start in place. `_log` repeats this on `log1p` energy.
  Every map term lost: `map` scored 0.19664 vs 0.19658 for `scalar`, and
  the rotated structure did better than the aligned one, raw or logged.

Source: [HCRC Map Task Corpus](https://groups.inf.ed.ac.uk/maptask/maptasknxt.html),
Human Communication Research Centre, Universities of Edinburgh and Glasgow.
Derived measurements use NXT 2.2 annotations ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/))
and stereo recordings ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Audio uses conversations 1 and 2 per group, excluding the truncated `q6ec2`
WAV (31 dialogues, 62 speakers). No recordings or transcripts are bundled.

Run `python examples/maptask/run.py` from the repository root with Python
3.11+, NumPy and Cargo. It reads about 1.2 GB over the network without
saving the inputs. `--timing-only` needs just the annotation ZIP; `--cache`
reads the original ZIP and WAV filenames from a local directory instead.
The [driver](examples/maptask/run.py) prints scores to stdout and
[Rust replay](examples/maptask/main.rs) measurements to stderr.

### III.C. When is a rejected query plan worth another try?

**The row count mattered more than the audit.** A hash join and a nested loop
both count the rows that pass the same filter. On this workload, remembering
which plan won the first comparison at each count was enough. Epi's second
observer had a use when the count was noisy, but no consistent advantage
over a running mean of absolute changes.

First, is there anything to recover? In Google's [Kepler](https://doi.org/10.1145/3588963)
[Stack Parametric Query Dataset](https://storage.googleapis.com/gresearch/stack_parametric_query_dataset/stack_parametric_query_dataset.zip)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), 3,543 of 3,551
same-template plan pairs won in **both** directions across parameter settings.
For 2,824 pairs, even doubling the slowest repeat of the winning plan still
beat the fastest losing repeat in each direction, somewhere in the data.
The [derived counts](results/plan_recovery_kepler.txt) cover 4,288,777 bindings
in 87 templates. Require at least two repeats and strict separation; omit
101 default timeouts and 8,624,249 censored plan/binding results. These are
selected plan covers and synthetic bindings, **not** a history of drift.

The [PostgreSQL experiment](examples/plan_recovery/measure.py) instead holds
the SQL fixed: `SELECT sum(f.v) FROM picks p JOIN facts f ON f.id = p.id WHERE p.active`.
Each table has 32,768 rows. With stale statistics PostgreSQL 16.2 estimated
17,908 matches and chose hash throughout. The measured winner changed between
4,096 and 8,192 matches in both measurement orders.

**Live runs.** Two schedules of 2,048 requests per policy, reversing policy
order. Numbers are averages of the [two trials](results/plan_recovery_live.txt),
in ms per request except for the comparison count. Foreground is server
planning plus execution; tail is the mean of the slowest 21, not p99.

| Policy | Comparisons | Shadow CPU | Foreground | p99 | Tail | Wall cycle |
|---|---:|---:|---:|---:|---:|---:|
| Stale plan | 0 | 0 | 8.49 | 14.73 | 16.25 | 9.36 |
| Epi audit + `CostRouter` | 115.5 | 0.614 | 8.09 | 14.78 | 17.89 | 9.48 |
| Epi audit + last winner | 115.5 | 0.626 | 4.70 | 17.35 | 27.71 | 5.97 |
| Above-mean change + last winner | 85 | 0.393 | 4.72 | 18.07 | 28.32 | 5.86 |
| First winner per count | 16 | 0.061 | 4.33 | 13.61 | 22.34 | 5.09 |

The cache nearly halved mean latency but made the worst 1% slower than
staying on hash. `EXPLAIN ANALYZE` reveals the error (actual minus estimated
rows) **after** the request. A paid alternative runs on a second backend
with a copy of that state alongside the next request. A new result can first
change the request after that; cache hits need no comparison. Wall cycle
includes controller communication and waiting for the alternative, not table
reloads. Overlap measures intersecting client calls, not simultaneous CPU use.
This is one local query with controlled data, not production traffic.

- **Replay.** The [frozen measurements](results/plan_recovery_measurements.txt)
  contain 128 warm timings per plan per power-of-two count, loop first going
  up and hash first going down. Four permutations per order reuse those
  timings, dwelling for 1, 1, 2, 4, 8, 16, 32 and 64 requests at each level.
  [Replay](results/plan_recovery.txt) charges the alternate plan's block-average
  backend CPU and applies results on the next request. Rust decision time is
  separate, on stderr. `fresh` gets free `ANALYZE`; `winner` uses nine separate
  calibration timings per plan and `lagged` uses the previous calibrated winner.
  Recovery lag counts requests until a returning winner is chosen, including
  zero and the entire interval on a miss. The cache matched `lagged` here;
  at 8,192 rows only 83/128 and 107/128 pairs agreed with calibration.
- **What Epi did.** [Two 16×16 probes](examples/plan_recovery/main.rs) track
  row error and its normalized forecast miss. `audit` compares when the miss
  exceeds its forecast; `previous` substitutes the last miss. `change` tests
  every change, `delta` only changes larger than the prior mean magnitude.
  All test initially. Periods span 1 through 1,024 by doubling, plus `once`.
  Only paid pairs train the routers: last winner, an EWMA (0.25) plus maximum
  surprise, Epi cost and risk, or a learned cut supplied with the direction
  loop-to-hash. Epi's plan costs are not conditioned on the count. It chose
  hash over 91% of the time under `audit`, missing 20 of 40.25 returns on
  average. `delta` and the exact cache were follow-up controls.
- **Break the signal.** Hide the count (`flat`), rotate it half a schedule
  offline (`shift`), or simulate sampling 32,768 rows with replacement
  (`sample`), keeping costs fixed. With sampling, the cache needed 717.25
  checks. Epi audit + last needed 95.25 versus 125.75 for `delta` + last,
  but averaged 4.74 vs 4.48 ms. A separate optional live `--resample` changes
  the actual table counts instead. Disk exhaustion stopped it after two trials;
  those rows are marked incomplete and excluded above.

From the root, Python 3.11 and Cargo suffice for the frozen replay:

```powershell
python -B examples\plan_recovery\run.py results\plan_recovery_measurements.txt
python -B -m unittest discover -s examples\plan_recovery
cargo test --locked --release --example plan_recovery
```

For fresh data, use a disposable environment and ample temporary disk space.
The [live driver](examples/plan_recovery/live.py) checks projected table
rewrites per trial. Both PostgreSQL drivers start and remove a private
loopback cluster. The [static audit](examples/plan_recovery/kepler.py)
streams the original 2.87 GB ZIP linked above without extracting it.

```powershell
python -m venv target\plan-env
$py = '.\target\plan-env\Scripts\python.exe'
& $py -m pip install pgserver==0.1.4 'psycopg[binary]==3.3.11' psutil==7.2.2 ijson==3.6.0
$pg = 'target\plan-env\Lib\site-packages\pgserver\pginstall\bin'
& $py -B examples\plan_recovery\measure.py $pg | Set-Content -Encoding ascii target\measurements.txt
& $py -B examples\plan_recovery\run.py target\measurements.txt
& $py -B examples\plan_recovery\live.py $pg
& $py -B examples\plan_recovery\kepler.py target\stack_parametric_query_dataset.zip
```

### III.D. Which observation changes the better action?

**The relationship mattered. The lattice was replaceable.** Among six
anonymous readings, the [experiment](examples/payoff/main.rs) recovered a
hidden pair in 40/40 trials where neither reading predicted the winner
alone. Ordinary means recovered it just as often.

Training exposes both costs after each decision. Keep one Epi per winning
action. Each binding predicts the absolute gap typical of its winner.
A zero reference includes individual nonnegative readings in the same
competition. Before updating, each gap votes for the nearer forecast,
falling back to the cheaper action so far if it cannot distinguish them.
A wrong vote costs the difference between actions. Keep the lowest total
loss, preferring a constant action on ties. Freeze the selected rule before
testing. The observation, direction and cutoff are learned; the family
of rules (one cut on one reading or absolute gap) is supplied.

The [report](results/payoff.txt) separates seeds 0-19 from a second batch,
20-39. Each synthetic trial has 256 training and 256 fresh test inputs.
Another reading adds the same cost to both actions. `mean` replaces the
two forecasts with means of the raw gaps on exactly the same events.
`stump` searches every distinct split in both directions on training data.

- **Interaction.** For two independent uniform readings, the winner depends
  on whether they occupy opposite halves of the unit interval (`xor`).
  Individual readings alone gave 50.3% error, Epi gaps 17.3%, raw means
  17.0%. For gap `d` below 1/2 the opposite- and same-half joint densities
  are `2d` and `2(1-2d)`; above 1/2 only opposite halves occur. They cross
  at 1/3. The conditional mean gaps, 1/2 and 1/6, put their midpoint exactly
  there. The best decision from this gap alone has error 1/6.
- **Limits.** For a single reading crossing a random threshold, Epi found
  it 30/40 times and the stump 40/40. When costs were the two readings
  themselves (`order`), no method recovered the pair: exchanging the
  readings preserves their absolute gap but reverses the winner. One
  reading could still improve the decision without identifying both.
- **False discoveries.** With random winners, `epi` selected a nonconstant
  rule 38/40 times. A follow-up check (`*`) requires both chronological
  training halves to independently choose the same inputs and direction as
  the full fit. It kept all 40 XOR pairs and no null splits for `epi` and
  `mean`. This is not a statistical guarantee.
- **Transfer.** Hide the previous PostgreSQL count among five independently
  permuted count schedules. Train on one measurement order and test on
  the reverse with a different schedule. The latest binding forecast
  identified the count alone in 3/8 replays. Averaging binding forecasts
  (`epi-avg`, a follow-up) and raw means both found it in 8/8. Mean excess
  over the faster plan was 2.089, 0.154 and 0.149 ms respectively, versus
  1.721 ms for the training-best fixed plan. Requiring replication left
  only 2/8 `epi-avg` and 3/8 `mean` splits. These reuse the two timing
  sweeps from III.C; they are not eight independent database trials.

Run the [scorer](examples/payoff/run.py) with `python -B -m examples.payoff.run`
from the root (Python 3.11 and Cargo, no downloads of data). Test with
`cargo test --locked --release --example payoff` and
`python -B -m unittest examples.payoff.test_run`.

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
