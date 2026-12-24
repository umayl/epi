#![cfg(feature = "ablation")]
#![allow(clippy::duplicate_mod)] // Standalone binaries each import their own common module.

#[path = "../examples/01_sabotaged_sensors.rs"]
mod ex01;
#[path = "../examples/02_scrambled_room.rs"]
mod ex02;
#[path = "../examples/03_oracle_router.rs"]
mod ex03;
#[path = "../examples/04_minichess.rs"]
mod ex04;
#[path = "../examples/05_epi_council.rs"]
mod ex05;
#[path = "../examples/pattern_01_quadrants.rs"]
mod pattern01;
#[path = "../examples/pattern_02_cost_router.rs"]
mod pattern02;
#[path = "../examples/pattern_03_fast_slow_cascade.rs"]
mod pattern03;
#[path = "../examples/pattern_04_peer_audit.rs"]
mod pattern04;
#[path = "../examples/pattern_05_elastic_ensemble.rs"]
mod pattern05;
#[path = "../examples/pattern_06_keyed_pool.rs"]
mod pattern06;
#[path = "../examples/pattern_07_object_segmenter.rs"]
mod pattern07;
#[path = "../examples/pattern_08_relation_tracker.rs"]
mod pattern08;
#[path = "../examples/pattern_09_backoff_tree.rs"]
mod pattern09;

fn fingerprint(report: &str) -> &str {
    report
        .lines()
        .find(|line| line.starts_with("decisions fp=0x"))
        .expect("decision fingerprint")
}

macro_rules! reduced_test {
    ($name:ident, $example:ident) => {
        #[test]
        fn $name() {
            use $example::common::{RunCfg, Scale};
            let cfg = RunCfg {
                seeds: 100..102,
                scale: Scale::Reduced,
                scramble_truth: false,
            };
            let report = $example::run(&cfg);
            assert_eq!(report, $example::run(&cfg));
            let scrambled = $example::run(&RunCfg {
                scramble_truth: true,
                ..cfg
            });
            assert_eq!(fingerprint(&report), fingerprint(&scrambled));
            assert_ne!(report, scrambled, "scrambling must affect the scorer");
        }
    };
}

reduced_test!(sabotaged_sensors, ex01);
reduced_test!(scrambled_room, ex02);
reduced_test!(oracle_router, ex03);
reduced_test!(minichess, ex04);

#[test]
fn report_headers_identify_the_registered_experiments() {
    for name in [
        "01_sabotaged_sensors",
        "02_scrambled_room",
        "03_oracle_router",
        "04_minichess",
        "05_epi_council",
    ] {
        let report = std::fs::read_to_string(format!("results/{name}.txt")).unwrap();
        assert_eq!(
            ex01::common::header(name),
            report.split_inclusive('\n').next().unwrap()
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn seed_workers_share_the_callers_rayon_pool() {
    use ex01::common::{par_seeds, workers, Fingerprint};
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        assert_eq!(workers(), pool.current_num_threads());
        par_seeds(100..113, workers(), &mut Fingerprint::new(), |_, _| {
            assert!(pool.current_thread_index().is_some());
        });
    });
}

#[test]
fn seed_workers_fold_results_and_decisions_in_seed_order() {
    use ex01::common::{par_seeds, Fingerprint};
    let run = |workers| {
        let mut fp = Fingerprint::new();
        let values = par_seeds(100..113, workers, &mut fp, |seed, fp| {
            let spin = (113 - seed) * 20_000;
            let value = (0..spin).fold(seed, |acc, k| acc.rotate_left(5) ^ k);
            fp.key(seed);
            fp.key(value);
            (seed, value)
        });
        let mut report = String::new();
        fp.report(&mut report);
        (values, report)
    };
    let serial = run(1);
    assert!(serial.0.iter().map(|&(seed, _)| seed).eq(100..113));
    assert_eq!(run(4), serial);
}

#[test]
fn epi_council() {
    use ex05::common::{RunCfg, Scale};
    let cfg = RunCfg {
        seeds: 100..102,
        scale: Scale::Reduced,
        scramble_truth: false,
    };
    let report = ex05::run(&cfg);
    assert_eq!(report, ex05::run(&cfg));
    assert!(report.contains("post-shock material pulse"));
    assert!(report.contains("rogue-feed quarantine"));
    assert!(report.contains("council Epi K anomaly"));
    assert!(report.contains("memory_bytes limitation"));
    let quarantine = report
        .lines()
        .find(|line| line.starts_with("rogue-feed quarantine:"))
        .unwrap()
        .split(": ")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<f64>()
        .unwrap();
    assert!(quarantine > 0.0, "{report}");
}

#[test]
fn quadrants_isolate_each_fault_then_release_zoom_state() {
    for width in [8, 16] {
        let trial = pattern01::run(width);
        assert!(trial.latency.iter().all(Option::is_some), "{trial:?}");
        assert_eq!(trial.false_alarms, 0);
        assert_eq!(trial.collapses, trial.latency.len());
        assert!(trial.resting_bytes < trial.peak_bytes);
    }
}

#[test]
fn compositional_pattern_examples_run_with_explicit_tradeoffs() {
    let router = pattern02::composed();
    let router_flat = pattern02::flat();
    assert!(router.total_cost.is_finite());
    assert!(router.bytes > router_flat.bytes);

    let cascade = pattern03::composed();
    let cascade_flat = pattern03::flat();
    assert!(cascade.slow_updates > 0);
    assert!(cascade.bytes > cascade_flat.bytes);

    let ensemble = pattern05::run();
    let ensemble_flat = pattern05::flat();
    assert!(ensemble.bytes > 0);
    assert!(ensemble.bytes > ensemble_flat.bytes);
    assert!(ensemble.max_reserves <= 2);

    let pool = pattern06::composed();
    let pool_flat = pattern06::flat();
    assert_eq!(pool.members, 4);
    assert!(pool.bytes > pool_flat.bytes);

    let segments = pattern07::composed();
    let segments_flat = pattern07::flat();
    assert_eq!(segments.objects, 2);
    assert!(segments.bytes < segments_flat.bytes);

    let relations = pattern08::composed();
    let relations_flat = pattern08::flat();
    assert_eq!(relations.relations, 66);
    assert_eq!(relations.backward_deltas, 66);
    assert!(relations.bytes > relations_flat.bytes);

    let backoff = pattern09::composed();
    let backoff_flat = pattern09::flat();
    assert_eq!(backoff.cold_leaves, backoff_flat.cold_leaves);
    assert!(backoff.cold_error < backoff_flat.cold_error);
    assert!(backoff.bytes < backoff_flat.bytes);
}

#[test]
fn peer_audit_quarantines_then_recovers_as_the_old_gap_anchor_decays() {
    // Independent diagnostic replay of one audit pair, never fed to the actors.
    let mut pair = epi::Probe::new(16, true).unwrap();
    let mut previous = None;
    let mut old_anchor = None;
    let mut decay_observed = false;
    let trial = pattern04::run(|t, signals, audit| {
        let endpoints = (signals[0], signals[pattern04::SUBJECT]);
        if previous != Some(endpoints) {
            pair.step((endpoints.0 - endpoints.1).abs()).unwrap();
            previous = Some(endpoints);
        }
        let binding = audit
            .bindings()
            .into_iter()
            .find(|b| (b.i, b.j) == (0, pattern04::SUBJECT))
            .unwrap();
        assert_eq!(binding.steps, pair.steps());
        assert_eq!(binding.gap_now, pair.forecast().unwrap());
        let lattice = pair.lattice();
        if t + 1 == pattern04::EXPIRY {
            assert!(!audit.trusted()[pattern04::SUBJECT]);
            let i = (0..lattice.cells())
                .filter(|&i| lattice.anchors()[i])
                .max_by(|&a, &b| lattice.mu()[a].total_cmp(&lattice.mu()[b]))
                .expect("anchor for the intervention gap");
            old_anchor = Some((i, lattice.r()[i]));
        } else if let Some((i, r)) = old_anchor {
            if !audit.trusted()[pattern04::SUBJECT] && lattice.anchors()[i] && lattice.r()[i] < r {
                decay_observed = true;
            }
        }
    });
    assert!(
        trial.quarantine.is_some_and(|ticks| ticks <= 5),
        "{trial:?}"
    );
    assert!(decay_observed);
    assert!(trial.recovery.is_some() && trial.final_trusted, "{trial:?}");
}
