#![cfg(feature = "ablation")]

use epi::{render, Epi, EpiError, Probe};

fn epi(channels: usize, bind: bool, risk: bool) -> Epi {
    Epi::with_ablation(channels, 16, bind, risk, true).unwrap()
}

#[test]
fn binding_gates_steps_by_raw_changes() {
    let mut bound = epi(3, true, false);
    let idle_bytes = bound.memory_bytes();
    let idle_allocated_bytes = bound.allocated_memory_bytes();
    assert_eq!(bound.bindings().len(), 3);
    assert!(bound
        .bindings()
        .iter()
        .all(|binding| binding.gap_now.is_none()));
    let first = bound.observe(&[1.0, 2.0, 3.0]).unwrap();
    assert!(bound.memory_bytes() > idle_bytes);
    assert!(bound.allocated_memory_bytes() > idle_allocated_bytes);
    let active_bytes = bound.allocated_memory_bytes();
    assert_eq!(first.world_forecast, None);
    assert_eq!(first.trusted, [true; 3]);
    assert_eq!(first.fused, Some(2.0));
    assert_eq!(first.pulse.bind.steps, 3);
    let same = bound.observe(&[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(bound.allocated_memory_bytes(), active_bytes);
    assert_eq!(same.world_forecast, Some(2.0));
    assert_eq!(same.pulse.bind, first.pulse.bind);
    let next = bound.observe(&[1.0, 2.0, 4.0]).unwrap();
    assert_eq!(next.pulse.bind.steps, 5);
    assert!(next.trusted.contains(&true));
    assert_eq!(
        bound
            .bindings()
            .iter()
            .find(|b| (b.i, b.j) == (0, 1))
            .unwrap()
            .steps,
        1
    );
    assert_eq!(next.pulse.probes.steps, 9);
    assert_eq!(next.pulse.self_model, next.pulse.world);
}

#[test]
fn invalid_inputs_do_not_advance_layers() {
    let mut epi = epi(2, true, true);
    let before = epi.pulse();
    assert_eq!(
        epi.observe(&[]),
        Err(EpiError::Width {
            expected: 2,
            got: 0
        })
    );
    assert_eq!(
        epi.observe(&[1.0, f64::INFINITY]),
        Err(EpiError::NonFinite {
            at: 1,
            x: f64::INFINITY
        })
    );
    assert_eq!(
        epi.record_outcome(7, f64::NEG_INFINITY),
        Err(EpiError::NonFinite {
            at: 0,
            x: f64::NEG_INFINITY
        })
    );
    assert_eq!(epi.pulse(), before);
    assert_eq!(epi.value(7).unwrap(), None);
}

#[test]
fn clone_preserves_state_and_memory_bytes_are_read_only() {
    let mut epi = epi(2, true, true);
    let empty_bytes = epi.memory_bytes();
    epi.observe(&[1.0, 2.0]).unwrap();
    epi.record_outcome(7, 3.0).unwrap();
    let before = epi.memory_bytes();
    assert!(before > empty_bytes);
    let mut cloned = epi.clone();
    let clone_before = cloned.memory_bytes();
    assert_eq!(cloned.memory_bytes(), clone_before);
    assert_eq!(epi.memory_bytes(), before);

    let expected = epi.observe(&[2.0, 3.0]).unwrap();
    let actual = cloned.observe(&[2.0, 3.0]).unwrap();
    assert_eq!(actual, expected);
    epi.record_outcome(7, 4.0).unwrap();
    cloned.record_outcome(7, 4.0).unwrap();
    assert_eq!(cloned.pulse(), epi.pulse());
    assert_eq!(cloned.bindings(), epi.bindings());
    assert_eq!(cloned.value(7).unwrap(), epi.value(7).unwrap());
    let clone_after = cloned.memory_bytes();
    assert_eq!(cloned.memory_bytes(), clone_after);
}

#[test]
fn choice_explores_imputed_ties_and_preserves_the_action_loop() {
    let mut epi = epi(0, false, false);
    assert_eq!(epi.observe(&[]).unwrap().fused, None);
    assert_eq!(epi.choose(&[]), Err(EpiError::EmptyCandidates));
    assert_eq!(epi.choose(&[4, 2, 2]).unwrap(), 2);
    assert_eq!(epi.last_self_value_miss(), None);
    epi.record_outcome(2, 10.0).unwrap();
    assert_eq!(epi.risk(2).unwrap(), None);
    let before = epi.pulse();
    assert_eq!(epi.choose(&[4, 2, 2]).unwrap(), 4);
    assert_eq!(epi.pulse(), before);
    epi.record_outcome(2, 7.0).unwrap();
    assert_eq!(epi.risk(2).unwrap(), Some(3.0));
    assert_eq!(epi.outcomes(2), 2);
    assert_eq!(epi.pulse().risk.steps, 1);
    assert_eq!(epi.pulse().self_model.steps, 2);
    let mut value = Probe::new(16, true).unwrap();
    let mut model = Probe::new(16, true).unwrap();
    let expected = [10.0, 7.0].map(|x| model.step(value.step(x).unwrap().miss).unwrap().miss);
    assert_eq!(epi.last_self_value_miss(), Some(expected[1]));
}

#[test]
fn render_marks_empty_lattice_with_terminated_rows() {
    let probe = Probe::new(2, true).unwrap();
    assert_eq!(render(probe.lattice()), "..\n..\n");
}
