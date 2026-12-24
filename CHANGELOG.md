# Changelog

## 0.5.1 - 2026-12-24

- Pinned `pd0` to revision `b5727b8` (still `0.4.0`, same API). Its settling loop now keeps candidates as one bit per cell, walks them with trailing-zero counts and rules out empty cells and full anchors for the whole event. Forecasts and settle counts are bit-identical. Its scratch grew from 4,096 to 10,528 bytes at side 16, so each Epi that owns a scratch holds about 6.4 KB more.
- Cached each key's risk ceiling when its outcome is recorded. `choose` reads two cached numbers per candidate instead of building a map and scanning the risk probe's anchors. Adds 8 bytes per key.
- With `--features parallel`, pair probes now step on Rayon workers when more pairs move than there are threads, as channel probes already did. Trust and running gaps are then applied in pair order, so results match the sequential path bit for bit, including the error and partial state left by an overflowing gap.
- `preallocate_bytes` measures a real candidate scratch instead of assuming its size.
- Examples 01–05 share one seed scheduler. Worker threads pull the next seed from an atomic counter; results and decision fingerprints are folded back in seed order. 01–03 previously ran their seeds sequentially, and 04–05 used a fixed round-robin split.
- Restored both registered version identifiers in the frozen report header. The running Epi and `pd0` versions go to stderr. `--verify` still checks every byte.

### Recorded runtime and memory

Median of three interleaved release runs per build on a shared Windows host (Intel Core i5-8400T, 6 cores, 6 threads, 1.70 GHz base, rustc 1.99.1), excluding compilation. *pd0 only* is 0.5.0 compiled against the new `pd0`. The core runs used `ablation` without `parallel`. Bytes are the largest end-of-seed `allocated_memory_bytes()`.

| Core workload | 0.5.0 (s) | `pd0` only (s) | 0.5.1 (s) | Speedup | CPU time (s) | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| 01 Sabotaged sensors | 26.314 | 16.709 | 3.855 | 6.8× | 23.5 → 15.3 | 778,658 → 791,714 |
| 02 Scrambled room | 194.337 | 128.421 | 35.304 | 5.5× | 179.7 → 124.2 | 2,613,876 → 2,620,404 |
| 03 Oracle router | 26.373 | 15.193 | 3.866 | 6.8× | 23.3 → 15.6 | 496,824 → 509,960 |
| 04 Minichess | 71.334 | 41.098 | 42.427 | 1.7× | 228.3 → 145.4 | 35,055,858 → 35,073,762 |
| 05 Council | 5.344 | 4.211 | 3.803 | 1.4× | 20.5 → 16.1 | 15,049,017 → 15,102,217 |

The new `pd0` removes about a third of the CPU work. Seed threads turn that into wall-clock time for 01–03; 04 and 05 were already threaded. The host was under other load and single runs of one build varied widely (02 on 0.5.1 took 24.7–52.1 s), so CPU time is the steadier figure.

Pattern examples, median of five runs, 0.5.0 → 0.5.1. Outputs are identical apart from timings and bytes.

| Composition | Flat Epi (s) | Composed (s) | Flat / composed bytes |
|---|---:|---:|---:|
| pattern_01 QuadrantTree, 64 | 0.499 → 0.366 | 0.143 → 0.109 | 39,113,220 / 1,194,272 |
| pattern_01 QuadrantTree, 256 | 4.917 → 3.396 | 0.184 → 0.139 | 617,591,412 / 1,589,184 |
| pattern_02 CostRouter | 0.0186 → 0.0138 | 0.0307 → 0.0226 | 123,778 / 198,674 |
| pattern_03 FastSlowCascade | 0.0184 → 0.0137 | 0.0626 → 0.0472 | 123,778 / 461,892 |
| pattern_04 PeerAudit | 0.0447 → 0.0309 | 0.299 → 0.203 | 348,837 / 951,362 |
| pattern_05 ElasticEnsemble | 0.0281 → 0.0215 | 0.112 → 0.087 | 180,055 / 726,282 |
| pattern_06 KeyedPool | 0.0511 → 0.0373 | 0.0489 → 0.0354 | 255,120 / 314,436 |
| pattern_07 ObjectSegmenter | 0.242 → 0.162 | 0.091 → 0.065 | 39,113,220 / 1,590,512 |
| pattern_08 RelationTracker | 0.175 → 0.139 | 0.712 → 0.498 | 1,531,624 / 43,094,010 |
| pattern_09 BackoffTree | 0.367 → 0.256 | 0.111 → 0.084 | 36,668,153 / 726,475 |

Wide flat Epis with `--features parallel` on six threads, same outputs:

| Flat Epi | Sequential (s) | `parallel` (s) | Speedup |
|---|---:|---:|---:|
| pattern_01, 64 channels (2,016 pairs) | 0.366 | 0.126 | 2.9× |
| pattern_01, 256 channels (32,640 pairs) | 3.396 | 1.239 | 2.7× |
| pattern_07 | 0.162 | 0.061 | 2.7× |
| pattern_08 | 0.139 | 0.046 | 3.0× |

Against 0.5.0 the 256-channel flat Epi runs 4.0× faster. With `parallel`, examples 01–05 share one Rayon pool instead of adding a second set of seed threads. `RAYON_NUM_THREADS` controls the pool size. When there are enough seeds to occupy the pool, the examples use `with_probe_parallelism(false)` to avoid scheduling nested jobs. Smaller batches can use the same pool for probes.

In a separate check, each full experiment ran once with and once without `parallel`, alternating which build went first. All ten `--verify` runs matched the frozen bytes. Across the five experiments, seed threads alone took 84.8 s wall / 323.2 s CPU and the shared pool took 81.2 s wall / 326.1 s CPU. The wall-time difference is within the variation observed on this host.

## 0.5.0 - 2026-12-22

- Added `Epi::pair_bindings()` for allocation-free pair-order inspection; `Epi::bindings()` keeps its existing sorted output.

## 0.4.0 - 2026-12-21

- Replaced `EpiConfig` with `Epi::new` and `Epi::with_ablation`. Registered ablations require `--features ablation`.
- Moved probes into parallel arrays, made `pd0` scratch lazy/shareable across Epi agents, and cached trust by changed gap rows. Added optional byte-budget and full prewarming without a learning cap. The opt-in `parallel` feature uses Rayon for independent channel probes. Depends on the published `pd0` `v0.4.0` tag for the scalar observation API.
- Kept the reference headers and council layout accounting for byte-for-byte verification. Live allocated-state measurements are separate from the historical report.
- Added decision, ensemble, attention and perception patterns, the shared `SignalBus`, and nine standalone demos. `BackoffTree` shares Epi forecasts across related keys in a sparse hierarchy.

### Recorded runtime and memory

One release run per workload on the same Windows host, excluding compilation. The core baseline is the earlier pre-pool implementation; current values use the SoA probe pool, lazy/shared scratch, and scalar observation API. These are single observations, not confidence intervals. All five registered core reports verified.

| Core workload | Before (s) | After (s) | Before bytes | After bytes |
|---|---:|---:|---:|---:|
| 01 Sabotaged sensors | 24.461 | 21.506 | 777,514 | 778,658 |
| 02 Scrambled room | 203.215 | 169.206 | 2,622,172 | 2,613,876 |
| 03 Oracle router | 24.721 | 21.536 | 489,768 | 496,824 |
| 04 Minichess | 56.630 | 48.024 | 35,338,402 | 35,055,858 |
| 05 Council | 4.912 | 4.937 | 15,195,265 | 15,049,017 |

| Composition | Flat Epi: time / bytes | Composed: time / bytes |
|---|---:|---:|
| pattern_01 QuadrantTree, 64 | 0.482544 s / 39,106,692 | 0.158088 s / 1,187,744 |
| pattern_01 QuadrantTree, 256 | 4.810718 s / 617,584,884 | 0.183501 s / 1,582,624 |
| pattern_02 CostRouter | 0.027036 s / 117,250 | 0.033549 s / 192,226 |
| pattern_03 FastSlowCascade | 0.019075 s / 117,250 | 0.065146 s / 455,412 |
| pattern_04 PeerAudit | 0.045229 s / 342,405 | 0.314757 s / 944,882 |
| pattern_05 ElasticEnsemble | 0.043161 s / 173,527 | 0.155879 s / 719,850 |
| pattern_06 KeyedPool | 0.058182 s / 248,592 | 0.052118 s / 308,004 |
| pattern_07 ObjectSegmenter | 0.340069 s / 39,106,692 | 0.098234 s / 1,583,952 |
| pattern_08 RelationTracker | 0.206306 s / 1,525,096 | 0.719138 s / 43,087,578 |

Byte counts use `allocated_memory_bytes()` and are logical state, not RSS. The tree examples report peak retained state; each other example sums the state defined by its own comparison. Pattern performance is workload-specific: the RelationTracker comparison deliberately shows the cost of 66 pair relations for 12 objects.

## 0.3.0

- Changed `L_bind` from comparing per-channel normalized coordinates, `|u_i - u_j|`, to the raw pairwise gap `|x_i - x_j|`. Per-channel normalization made the coordinates incomparable across sensors whose independent extrema differed; raw gaps retain the shared physical units required for relational comparison. The `pd0` probe still normalizes each pair's own gap history. Binding therefore assumes all compared channels have first been expressed in common units and scales.
- Removed an intermediate `Vec` allocation from the per-channel probe step loop. No learning rule, tunable hyperparameter, registered hypothesis, seed, or environment changed.
- Reran all five experiments. Verdicts are unchanged; numerical outcomes changed for H1.1, H1.2, H2.1, H2.2, and H4.3:

  | Hypothesis | v0.2.0 verdict/result | v0.3.0 verdict/result |
  | --- | --- | --- |
  | H1.1 | SUPPORTED, 0.676340 [0.435518, 0.917162], 40/50 | SUPPORTED, 0.780696 [0.576086, 0.985307], 42/50 |
  | H1.2 | SUPPORTED, 0.760000 [0.637392, 0.882608], 38/50 | SUPPORTED, 0.860000 [0.760386, 0.959614], 43/50 |
  | H2.1 | SUPPORTED, 0.632500 [0.630825, 0.634175], 50/50 | SUPPORTED, 0.636667 [0.631979, 0.641355], 50/50 |
  | H2.2 | DESCRIPTIVE, -0.011667 [-0.018014, -0.005319], 0/50 | DESCRIPTIVE, -0.007500 [-0.014947, -0.000053], 4/50 |
  | H3.1 | SUPPORTED, 6.140000 [5.629639, 6.650361], 50/50 | unchanged |
  | H3.2 | SUPPORTED, 4.160437 [3.499650, 4.821224], 47/50 | unchanged |
  | H4.1 | NOT SUPPORTED, 0.152284 [-0.032397, 0.336965], 12/20 | unchanged |
  | H4.2a | NOT SUPPORTED, 0.000000 [0.000000, 0.000000], 0/20 | unchanged |
  | H4.2b | NOT SUPPORTED, 0.001249 [-0.001323, 0.003822], 6/20 | unchanged |
  | H4.3 | SUPPORTED, 0.028301 [0.018255, 0.038347], 18/20 | SUPPORTED, 0.029656 [0.018700, 0.040612], 18/20 |
  | H4.4 | NOT SUPPORTED, -0.001249 [-0.003822, 0.001323], 4/20 | unchanged |
  | H4.5 | SUPPORTED, 0.173911 [0.091169, 0.256653], 19/20 | unchanged |

  In the sabotaged-sensor world, binding-on pre/post RMSE changed from 26.078706/22.328012 to 25.558481/22.223656; settled detection rose from 38/50 to 43/50, with median latency changing from 158 to 165 steps. Post-sabotage honest distrust fell from 7.9825% to 5.2450%, while stuck, drifting, and hijacked-channel distrust rose to 85.6400%, 97.4900%, and 95.8900%. The raw median still has lower post-sabotage RMSE (18.781120), and binding-on still has higher pre-sabotage RMSE than the raw median (18.161980); the result is not a general claim of superiority.

  In the scrambled-room world, precision@24 rose from 0.832500 to 0.836667; Pearson remains higher at 0.844167. In minichess, H4.3 rose from 0.028301 to 0.029656, with the same supported verdict. Council rogue-feed quarantine changed from 76.6% to 95.7%, and Council logical memory from 4,408 to 4,362 KiB. New full-run wall times were 24.846/197.290/23.011/50.6/5 seconds for experiments 01–05 on the recorded machine.

## 0.2.0

- Updated the `pd0` dependency from `v0.1.0` to `v0.2.0`. The build and all tests pass unchanged.
- Updated the `pd0` dependency from `v0.2.0` to `v0.2.1`, whose speedups are bit-exact. The frozen reports were regenerated: only their `pd0` header line and the `05_epi_council` logical-memory lines changed (each `Forecaster` now caches its next readouts, adding 0.18–0.26% to peak logical bytes); every outcome, interval, and decision fingerprint is identical.
- Updated the `pd0` dependency from `v0.2.1` to `v0.3.0`. Reason: in `v0.2.1` every refresh reset a cell's anchor to full strength, so a lattice fed a smooth signal mostly reproduced its last input and the binding layer's predicted gaps were close to instantaneous gaps. `v0.3.0` lets anchors decay toward the floor `max(refresh, (1 - beta) R)`, replaces `powi(2)` with exact squares, and adds bit-exact speedups. No `epi` code, hypothesis, metric, seed, or world changed. All five experiments were rerun; every verdict is unchanged:

  | Hypothesis | Verdict (both runs) | `pd0` v0.2.1 mean [95% CI], wins | `pd0` v0.3.0 mean [95% CI], wins |
  | --- | --- | --- | --- |
  | H1.1 | SUPPORTED | 0.323581 [0.129126, 0.518035], 34/50 | 0.676340 [0.435518, 0.917162], 40/50 |
  | H1.2 | SUPPORTED | 0.600000 [0.459359, 0.740641], 30/50 | 0.760000 [0.637392, 0.882608], 38/50 |
  | H2.1 | SUPPORTED | 0.620833 [0.614392, 0.627275], 50/50 | 0.632500 [0.630825, 0.634175], 50/50 |
  | H2.2 | DESCRIPTIVE | -0.023333 [-0.034075, -0.012592], 0/50 | -0.011667 [-0.018014, -0.005319], 0/50 |
  | H3.1 | SUPPORTED | 3.920000 [3.447089, 4.392911], 49/50 | 6.140000 [5.629639, 6.650361], 50/50 |
  | H3.2 | SUPPORTED | 3.074173 [2.511200, 3.637146], 47/50 | 4.160437 [3.499650, 4.821224], 47/50 |
  | H4.1 | NOT SUPPORTED | 0.156145 [-0.032617, 0.344908], 12/20 | 0.152284 [-0.032397, 0.336965], 12/20 |
  | H4.2a | NOT SUPPORTED | -0.000263 [-0.000814, 0.000288], 0/20 | 0.000000 [0.000000, 0.000000], 0/20 |
  | H4.2b | NOT SUPPORTED | -0.001513 [-0.003580, 0.000554], 2/20 | 0.001249 [-0.001323, 0.003822], 6/20 |
  | H4.3 | SUPPORTED | 0.025226 [0.016449, 0.034004], 19/20 | 0.028301 [0.018255, 0.038347], 18/20 |
  | H4.4 | NOT SUPPORTED | 0.001250 [-0.000932, 0.003432], 5/20 | -0.001249 [-0.003822, 0.001323], 4/20 |
  | H4.5 | SUPPORTED | 0.142957 [0.043681, 0.242234], 14/20 | 0.173911 [0.091169, 0.256653], 19/20 |

  Other changes: binding's pre-sabotage RMSE rose from 19.548 to 26.079 and its post-sabotage RMSE from 18.204 to 22.328, so binding no longer beats the raw median after sabotage (18.781); post-sabotage honest-channel distrust fell from 12.93% to 7.98%, and detection settled in 38/50 runs (median 158 steps) instead of 30/50 (median 191.5). In `05_epi_council`, Council survival moved from 23.033 to 22.833 plies/match, rogue-feed quarantine from 65.0% to 76.6%, and peak logical memory changed by -0.3% to +0.2%. Full-run wall times fell from 148.973/1219.963/169.244/539.264 s to 24.826/200.471/25.524/69.652 s, and Council throughput rose from 26.688 to 131.483 ticks/s on the same machine.

## 0.1.0

- Initial implementation and registered experiments, using the published `pd0` `v0.1.0` tag without changes.
- Confirmed before the first full run: H4.2 uses `last_settle() > 1`, H4.4 compares signed changes in that same reorganization fraction, and the normalized value-side self-model miss is exposed via the read-only `last_self_value_miss()` accessor for scoring.
- H2.2 is descriptive and has no directional verdict. The reduced oracle-router fixture uses three equal 40-event segments; the reduced minichess fixture uses one-game reporting blocks and flip windows. Neither reduction is used in full reports.
- The initial serial minichess attempt reached the 30-minute cap without producing verdicts. The approved retry parallelizes independent seeds, then folds results and the decision byte stream in ascending seed order. Reduced reports match the serial implementation byte for byte. No hypothesis, metric, seed, environment, or mechanism changed.

After the first full run, any bug fix that changes results must rerun all four experiments and record its reason and both sets of verdicts here.
