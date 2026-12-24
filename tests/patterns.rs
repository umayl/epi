use epi::{
    patterns::{
        BackoffTree, CounterfactualCandidate, CounterfactualPlanner, ElasticEnsemble, KeyedPool,
        ObjectSegmenter, ObjectUv, PatternError, PeerAudit, RelationTracker, SignalBus,
    },
    Epi, PD0Scratch,
};

#[test]
fn signal_bus_is_a_zero_copy_view_and_peer_audit_matches_epi() {
    let signals = [1.0, 2.0, 4.0];
    let bus = SignalBus::new(&signals);
    assert_eq!(bus.signals().as_ptr(), signals.as_ptr());
    assert_eq!(bus.len(), signals.len());

    let mut audit = PeerAudit::new(signals.len()).unwrap();
    let mut direct = Epi::new(signals.len()).unwrap();
    let mut shared = PD0Scratch::default();
    assert_eq!(
        audit.observe(bus, &mut shared).unwrap(),
        direct.observe_with_scratch(&signals, &mut shared).unwrap()
    );
}

#[test]
fn counterfactual_planner_scores_clones_without_mutating_the_actor() {
    let actor = Epi::new(1).unwrap();
    let mut planner = CounterfactualPlanner::new(actor);
    let mut scratch = PD0Scratch::default();
    let before = planner.actor().pulse();
    let candidates = [
        CounterfactualCandidate {
            key: 3,
            input: &[1.0],
            outcome: 2.0,
        },
        CounterfactualCandidate {
            key: 7,
            input: &[4.0],
            outcome: 1.0,
        },
    ];
    let scores = planner.evaluate(&candidates, &mut scratch).unwrap();
    assert_eq!(scores.len(), candidates.len());
    assert_eq!(planner.actor().pulse(), before);
    assert!(planner.peak_preview_bytes() > 0);
    assert!(planner
        .choose(&candidates, &mut scratch)
        .unwrap()
        .score
        .is_finite());
}

#[test]
fn relation_tracker_and_keyed_pool_reuse_a_shared_workspace() {
    let mut relations = RelationTracker::new(3).unwrap();
    let mut pool = KeyedPool::new();
    let mut scratch = PD0Scratch::default();
    let signals = [0.0, 2.0, 5.0];

    relations
        .observe(SignalBus::new(&signals), &mut scratch)
        .unwrap();
    assert_eq!(relations.bindings().len(), 3);
    assert_eq!(
        relations.local_uvs(),
        &[
            ObjectUv { u: 0.0, v: 0.0 },
            ObjectUv { u: 1.0, v: 0.0 },
            ObjectUv { u: 0.0, v: 1.0 },
        ]
    );
    relations
        .observe(SignalBus::new(&[1.0, 2.0, 6.0]), &mut scratch)
        .unwrap();
    assert_eq!(relations.backward_deltas(), &[1.0, 0.0, -1.0]);
    assert!(pool.observe(7, 1.0, &mut scratch).unwrap().is_some());
    pool.observe(7, 2.0, &mut scratch).unwrap();
    pool.observe(9, 3.0, &mut scratch).unwrap();
    assert_eq!(pool.len(), 2);
}

#[test]
fn relation_tracker_uses_multiple_bit_words_for_wide_object_sets() {
    let mut relations = RelationTracker::new(12).unwrap();
    let mut scratch = PD0Scratch::default();
    let signals: [f64; 12] = std::array::from_fn(|index| index as f64);
    relations
        .observe(SignalBus::new(&signals), &mut scratch)
        .unwrap();
    assert_eq!(relations.active_relation_bits().len(), 2);
    assert_eq!(relations.backward_deltas().len(), 66);
    assert_eq!(
        relations.active_relation_count(),
        relations
            .active_relation_bits()
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>()
    );
}

#[test]
fn elastic_ensemble_only_opens_reserves_on_external_relief() {
    let mut ensemble = ElasticEnsemble::new(1, 3).unwrap();
    assert!(ensemble.observe_with_relief(&[1.0], 4).is_err());
    assert_eq!(
        ensemble
            .observe_with_relief(&[1.0], 0)
            .unwrap()
            .active_reserves,
        0
    );
    assert_eq!(
        ensemble
            .observe_with_relief(&[2.0], 1)
            .unwrap()
            .active_reserves,
        1
    );
    assert_eq!(
        ensemble
            .observe_with_relief(&[1.0], 0)
            .unwrap()
            .active_reserves,
        0
    );
}

#[test]
fn object_segmenter_and_elastic_ensemble_validate_shape_and_reuse() {
    assert!(matches!(
        ObjectSegmenter::new(1),
        Err(PatternError::InvalidGridWidth(1))
    ));
    let mut segmenter = ObjectSegmenter::new(2).unwrap();
    let result = segmenter.observe(&[0.0, 0.0, 8.0, 8.0]).unwrap();
    assert_eq!(result.objects, vec![vec![2, 3]]);
    assert!(result.allocated_memory_bytes() > 0);

    let mut ensemble = ElasticEnsemble::new(2, 1).unwrap();
    let result = ensemble.observe(&[1.0, 4.0]).unwrap();
    assert_eq!(result.audit.trusted.len(), 3);
    assert!(result.active_reserves <= 1);
}

#[test]
fn backoff_tree_starts_a_new_key_from_its_directory_and_checks_paths() {
    let mut tree = BackoffTree::new(1).unwrap();
    assert!(matches!(
        tree.record(&[(&[1], true)]),
        Err(PatternError::PathLength {
            expected: 2,
            got: 1
        })
    ));
    for leaf in 0..8 {
        tree.record(&[(&[1, leaf], true), (&[2, leaf], false)])
            .unwrap();
    }
    assert_eq!(tree.tally(&[1, 0]).unwrap().trials, 1);
    assert_eq!(tree.rate(), Some(0.5));
    let paying = tree.estimate(&[1, 99]).unwrap();
    let failing = tree.estimate(&[2, 99]).unwrap();
    assert!(paying > failing, "{paying} vs {failing}");
    assert!(tree.directories() == 3 && tree.watchers() >= 1);
}
