use epi::{Epi, EpiError, PD0Scratch, Pd0Error};
use std::mem::size_of;

#[test]
fn default_api_enables_binding_and_risk() {
    let mut epi = Epi::new(2).unwrap();
    let observation = epi.observe(&[1.0, 2.0]).unwrap();
    assert_eq!(observation.pulse.bind.steps, 1);
    epi.record_outcome(7, 3.0).unwrap();
    epi.record_outcome(7, 4.0).unwrap();
    assert_eq!(epi.pulse().risk.steps, 1);
}

#[test]
fn resolution_constructor_uses_requested_side() {
    let mut epi = Epi::with_resolution(0, 2).unwrap();
    assert_eq!(epi.observe(&[]).unwrap().fused, None);
    assert!(matches!(
        Epi::with_resolution(0, 1),
        Err(EpiError::Pd0(Pd0Error::InvalidSide(1)))
    ));
}

#[test]
fn reservations_are_idempotent_and_never_limit_learning() {
    let mut cold = Epi::with_resolution(5, 4).unwrap();
    let mut full = cold.clone();
    let mut partial = cold.clone();
    let idle = partial.allocated_memory_bytes();
    partial.preallocate_bytes(0).unwrap();
    assert_eq!(partial.allocated_memory_bytes(), idle);
    partial.preallocate_bytes(4096).unwrap();
    let reserved = partial.allocated_memory_bytes();
    assert!(reserved > idle && reserved - idle <= 4096);
    partial.preallocate_bytes(4096).unwrap();
    assert_eq!(partial.allocated_memory_bytes(), reserved);
    full.preallocate_full().unwrap();
    let warm = full.allocated_memory_bytes();
    full.preallocate_full().unwrap();
    assert_eq!(full.allocated_memory_bytes(), warm);
    assert_eq!(full.bindings(), cold.bindings());
    assert_eq!(full.pulse(), cold.pulse());
    assert_eq!(full.memory_bytes(), cold.memory_bytes());

    // Assign keys before the pair range on some paths and after it on others.
    for (tick, key) in [7, 9, 7, 8, 9, 8, 1].into_iter().enumerate() {
        let x = [tick as f64, 5.0, 1.0, -2.0, key as f64];
        cold.record_outcome(key, x[0]).unwrap();
        let expected = cold.observe(&x).unwrap();
        for agent in [&mut partial, &mut full] {
            agent.record_outcome(key, x[0]).unwrap();
            assert_eq!(agent.observe(&x).unwrap(), expected);
            assert_eq!(agent.bindings(), cold.bindings());
            assert_eq!(agent.value(key).unwrap(), cold.value(key).unwrap());
            assert_eq!(agent.risk(key).unwrap(), cold.risk(key).unwrap());
            assert_eq!(
                agent.choose(&[1, 7, 8, 9]).unwrap(),
                cold.choose(&[1, 7, 8, 9]).unwrap()
            );
        }
    }
    assert!(partial.allocated_memory_bytes() > reserved);
}

#[test]
fn shared_scratch_preserves_results_without_per_epi_scratch_storage() {
    let mut owned = Epi::with_resolution(3, 4).unwrap();
    let mut shared = Epi::with_resolution(3, 4).unwrap();
    let mut scratch = PD0Scratch::default();

    for (tick, x) in [
        [0.0, 1.0, 2.0],
        [1.0, 1.0, 1.0],
        [2.0, -1.0, 4.0],
        [2.0, -1.0, 4.0],
    ]
    .into_iter()
    .enumerate()
    {
        owned.record_outcome(11, tick as f64).unwrap();
        shared
            .record_outcome_with_scratch(11, tick as f64, &mut scratch)
            .unwrap();
        assert_eq!(
            shared.observe_with_scratch(&x, &mut scratch).unwrap(),
            owned.observe(&x).unwrap()
        );
        assert_eq!(shared.bindings(), owned.bindings());
        assert_eq!(shared.value(11).unwrap(), owned.value(11).unwrap());
        assert_eq!(shared.risk(11).unwrap(), owned.risk(11).unwrap());
    }

    assert_eq!(
        owned.allocated_memory_bytes() - shared.allocated_memory_bytes(),
        size_of::<PD0Scratch>() + scratch.allocated_bytes()
    );
    assert!(scratch.allocated_bytes() > 0);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_probe_steps_match_sequential_shared_scratch() {
    let channels = rayon::current_num_threads() + 1;
    let mut sequential = Epi::with_resolution(channels, 2).unwrap();
    let mut seed_worker = sequential.clone().with_probe_parallelism(false);
    let mut parallel = Epi::with_resolution(channels, 2).unwrap();
    let mut scratch = PD0Scratch::default();

    for tick in 0..4 {
        let x: Vec<_> = (0..channels)
            .map(|i| ((i * (tick + 1)) % 7) as f64)
            .collect();
        let expected = sequential.observe_with_scratch(&x, &mut scratch).unwrap();
        assert_eq!(parallel.observe(&x).unwrap(), expected);
        assert_eq!(seed_worker.observe(&x).unwrap(), expected);
        assert_eq!(seed_worker.bindings(), sequential.bindings());
        assert_eq!(parallel.bindings(), sequential.bindings());
        assert_eq!(parallel.pulse(), sequential.pulse());
        assert_eq!(
            parallel.world_forecast().unwrap(),
            sequential.world_forecast().unwrap()
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_pair_overflow_keeps_the_sequential_error_state() {
    let channels = rayon::current_num_threads() + 2;
    let mut sequential = Epi::with_resolution(channels, 2).unwrap();
    let mut parallel = Epi::with_resolution(channels, 2).unwrap();
    let mut scratch = PD0Scratch::default();
    // Each channel is finite and steady; only the last pair's gap overflows.
    let mut x: Vec<_> = (0..channels).map(|i| i as f64).collect();
    x[channels - 2] = f64::MAX;
    x[channels - 1] = -f64::MAX;
    let expected = sequential.observe_with_scratch(&x, &mut scratch);
    assert!(matches!(
        expected,
        Err(EpiError::Pd0(Pd0Error::NonFinite(gap))) if gap.is_infinite()
    ));
    assert_eq!(parallel.observe(&x), expected);
    assert_eq!(parallel.bindings(), sequential.bindings());
    assert_eq!(parallel.pulse(), sequential.pulse());
    x[channels - 1] = 0.0;
    assert_eq!(
        parallel.observe(&x).unwrap(),
        sequential.observe_with_scratch(&x, &mut scratch).unwrap()
    );
    assert_eq!(parallel.bindings(), sequential.bindings());
}

#[test]
fn wide_trust_matches_full_ranking_across_mask_words() {
    fn median(xs: &mut [f64]) -> f64 {
        xs.sort_by(f64::total_cmp);
        (xs[(xs.len() - 1) / 2] + xs[xs.len() / 2]) / 2.0
    }
    let mut x = [0.0; 66];
    let mut epi = Epi::with_resolution(x.len(), 2).unwrap();
    epi.preallocate_full().unwrap();
    let prewarmed = epi.allocated_memory_bytes();
    for (index, value) in [(65, 8.0), (65, 8.0), (63, -3.0), (64, 5.0), (0, 2.0)] {
        x[index] = value;
        let observation = epi.observe(&x).unwrap();
        let mut rows = vec![Vec::new(); x.len()];
        for pair in epi.bindings() {
            rows[pair.i].push(pair.gap_now.unwrap());
            rows[pair.j].push(pair.gap_now.unwrap());
        }
        let scores: Vec<_> = rows.iter_mut().map(|row| median(row)).collect();
        let cutoff = median(&mut scores.clone());
        let trusted: Vec<_> = scores.iter().map(|&s| s <= cutoff).collect();
        let mut active: Vec<_> = x
            .iter()
            .zip(&trusted)
            .filter_map(|(&x, &yes)| yes.then_some(x))
            .collect();
        assert_eq!(observation.trusted, trusted);
        assert_eq!(observation.fused, Some(median(&mut active)));
        assert_eq!(epi.allocated_memory_bytes(), prewarmed);
    }
}
