use super::*;

#[test]
fn vector_couple_units_and_reference_moments_are_explicit() {
    let mut observer = Observer::default();
    observer.configure(true);
    let capture = Capture::begin(&observer, 56, 0.0005, 1, false);
    let j = V::new(1., 2., 3.);
    let couple = V::new(0.1, 0.2, 0.3);
    assert!(pair("test", "solver_final", Endpoint::body(0, None, false),
        Endpoint::body(1, Some(0), true), V::new(10.,20.,30.),
        [V::new(1.,2.,3.), V::new(4.,5.,6.)], V::z(), 0.004, false, j, couple));
    let ledger = capture.finish();
    assert!(!active());
    assert_eq!((ledger.pre_tick, ledger.post_tick), (56,57));
    assert!(ledger.body_velocity_impulses_complete && !ledger.hardware_validated);
    let row = &ledger.pairs[0];
    let expected_j: [f64;3] = (j*(REFERENCE_KG*0.001)).into();
    let expected_couple: [f64;3] = (couple*(REFERENCE_KG*1e-6)).into();
    assert_eq!(row.impulse_on_b_world_ns, expected_j);
    assert_eq!(row.pure_couple_on_b_world_nms, expected_couple);
    assert_eq!(row.normal_impulse_on_b_world_ns[0], 0.);
    assert_eq!(row.signed_gap_m, 0.004*0.001);
    let ja = -V::from(row.impulse_on_b_world_ns);
    let jb = -ja;
    let total = V::from(row.moment_on_a_about_reference_world_nms)
        + V::from(row.moment_reference_a_world_m).cross(&ja)
        + V::from(row.moment_on_b_about_reference_world_nms)
        + V::from(row.moment_reference_b_world_m).cross(&jb);
    assert!(total.norm() < 1e-21);
}

#[test]
fn arm_link_zero_never_aliases_static_body_zero() {
    let observer = Observer::default();
    let capture = Capture::begin(&observer, 0, 0.002, 0, true);
    arm_template(0, ArmTemplate { producer: "test_self", a: Endpoint::arm(0,None,false),
        b: Endpoint::arm(1,None,false), point_mm: V::zeros(), arms_mm: [V::zeros();2],
        normal: V::x(), gap_mm: 0., speculative: false });
    arm_final(0,V::x(),V::zeros());
    arm_finish_pass(1);
    let ledger = capture.finish();
    assert!(ledger.body_velocity_impulses_complete);
    assert!(!ledger.full_arm_momentum_complete && !ledger.static_reaction_impulses_complete);
    assert_eq!(ledger.pairs[0].a.kind, "arm");
    assert_eq!(ledger.pairs[0].a.body_id, None);
    assert_eq!(ledger.pairs[0].a.link_id, Some(0));
    assert_eq!(ledger.pairs[0].b.link_id, Some(1));
}

#[test]
fn capacity_loss_and_unknown_children_are_not_silent_completeness() {
    let observer = Observer::default();
    let capture = Capture::begin(&observer, 1, 0.002, 1, false);
    assert!(pair("test", "velocity_repair", Endpoint::body(0,None,true),
        Endpoint::body(1,None,true), V::zeros(), [V::zeros();2], V::z(), -1., false,
        V::z(), V::zeros()));
    CURRENT.with(|slot| {
        slot.borrow_mut().as_mut().unwrap().gravity.resize(MAX_RECORDS-1,
            GravityImpulse { body_id: 1, impulse_world_ns: [0.;3] });
    });
    assert!(!pair("test", "solver_final", Endpoint::body(0,None,false),
        Endpoint::body(1,None,false), V::zeros(), [V::zeros();2], V::z(), 0., false,
        V::z(), V::zeros()));
    let ledger = capture.finish();
    assert_eq!(ledger.unresolved_subshape_endpoints, 2);
    assert!(!ledger.body_velocity_impulses_complete && !ledger.static_reaction_impulses_complete);
    assert_eq!(ledger.dropped_records, 1);
}

#[test]
fn aborted_capture_clears_observation_context() {
    let mut observer = Observer::default();
    let epoch = observer.epoch;
    {
        let _capture = Capture::begin(&observer, 1, 0.002, 0, false);
        assert!(active());
    }
    assert!(!active());
    observer.configure(true);
    assert!(observer.epoch > epoch && observer.last.is_none());
}
