//! Cold-cache reconstruction of the ORIGINAL target52 physical initial state.
//! This is not a foreign snapshot loader or original warm-cache continuation.
use super::*;

fn initial_world() -> (World, f64) {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/target52-cold-initial.json"
    )).unwrap();
    assert_eq!(fixture["schema"], "legophys-target52-cold-initial-v1");
    let initial = &fixture["initial"];
    let robot_path = std::env::var("LEGOPHYS_TARGET52_ROBOT").expect("pinned robot XML path");
    let mut w = World::primitive_3001();
    assert_eq!(w.dt, initial["dt_s"].as_f64().unwrap());
    let poses: Vec<[f64; 7]> = serde_json::from_value(initial["poses_m_wxyz"].clone()).unwrap();
    let velocities: Vec<[f64; 6]> = serde_json::from_value(initial["velocities_m_s_rad_s"].clone()).unwrap();
    assert_eq!((poses.len(), velocities.len()), (100, 100));
    for (p, v) in poses.iter().zip(&velocities) {
        assert!(p.iter().chain(v).all(|x| x.is_finite()));
        let q = Quaternion::new(p[3], p[4], p[5], p[6]);
        assert!((q.norm_squared()-1.).abs() < 1e-12);
        w.poses.push(Isometry3::from_parts(
            (V::new(p[0], p[1], p[2])*1000.).into(), UnitQuaternion::new_unchecked(q)));
        w.bodies.push(Body {
            velocity: V::new(v[0],v[1],v[2])*1000.,
            spin: V::new(v[3],v[4],v[5]),
            inverse_mass: 1., inverse_inertia: M::zeros(),
        });
    }
    w.tick = initial["tick"].as_u64().unwrap();
    w.robot = Some(arm::coupled::Robot::from_reliability_fixture(
        std::path::Path::new(&robot_path), &w.poses, &w.shape, initial));
    assert!(w.cache.is_empty());
    assert_eq!(w.pick_state(), Some((52,0.)));
    let arms: Vec<[f64;7]> = serde_json::from_value(initial["arm_poses_m_wxyz"].clone()).unwrap();
    let max_initial_arm_error = w.arm_poses().iter().flatten().zip(arms.iter().flatten())
        .map(|(a,b)| (a-b).abs()).fold(0., f64::max);
    assert!(max_initial_arm_error < 1e-13, "{max_initial_arm_error}");
    (w, max_initial_arm_error)
}

#[test]
#[ignore = "5000-tick qualification; set LEGOPHYS_TARGET52_ROBOT to the pinned original so101.xml"]
fn target52_cold_initial_qualification() {
    arm::coupled::Robot::reliability_block(true);
    let (mut w, max_initial_arm_error) = initial_world();
    let start_z = w.poses()[51][2];
    let mut first_failed = None;
    for step in 0..5000 {
        let audit = std::env::var_os("LEGOPHYS_TARGET52_AUDIT").is_some()
            && (1279..=1281).contains(&step);
        AUDIT.with(|a| a.set(audit.then_some(step)));
        w.step(1);
        AUDIT.with(|a| a.set(None));
        if audit {
            println!("TARGET52_STAGE {}", serde_json::json!({"pick_step":step,
                "target_velocity":w.velocities()[51],"slip_m":w.pick_state().unwrap().1}));
        }
        if w.pick_state().unwrap().1 >= 0.0001 && first_failed.is_none() {
            first_failed = Some(step);
        }
        assert!(w.poses().iter().flatten().all(|v| v.is_finite()));
    }
    let lift = w.poses()[51][2]-start_z;
    let slip = w.pick_state().unwrap().1;
    let depth = w.arm_depth();
    let passed = lift >= 0.060 && slip < 0.0001 && depth < 0.00005;
    println!("TARGET52_COLD {}", serde_json::json!({
        "target":52,"ticks":5000,"initial_tick":2700,"initial_bodies":100,
        "initial_cache":"empty, not original warm continuation",
        "lift_m":lift,"slip_m":slip,"arm_peak_depth_m":depth,
        "max_initial_arm_error":max_initial_arm_error,
        "first_slip_failure_pick_step":first_failed,"passed":passed,
        "normal_block_attempted_accepted":arm::coupled::Robot::reliability_block(true),
        "test_only_native_active":arm::coupled::Robot::reliability_active_stats(),
        "gate":{"min_lift_m":0.060,"max_slip_m":0.0001,"max_arm_depth_m":0.00005}
    }));
    // Do not turn a task FAIL into a test PASS: qualification requires all gates.
    assert!(passed, "unchanged target52 cold-initial physical gates failed");
}

#[test]
#[ignore = "predeclared same-state transition intervention; set pinned robot XML"]
fn target52_same_transition_counterfactual() {
    arm::coupled::Robot::reliability_block(false);
    let (mut original, _) = initial_world();
    let start_z = original.poses()[51][2];
    original.step(1280); // Immediately BEFORE the previously measured burst.
    let snapshot = bincode::serialize(&original).unwrap(); // This exact test native only.
    let mut intervention: World = bincode::deserialize(&snapshot).unwrap();
    arm::coupled::Robot::reliability_context(Some(1280),"baseline");
    original.step(1);
    arm::coupled::Robot::reliability_context(None,"");
    original.step(5000-1281);
    let before_slip = original.pick_state().unwrap().1;
    assert_eq!(before_slip, 0.00024635767404602494); // Existing05 cold task exactly.
    arm::coupled::Robot::reliability_block(true);
    arm::coupled::Robot::reliability_context(Some(1280),"normal_block");
    intervention.step(1);
    arm::coupled::Robot::reliability_context(None,"");
    intervention.step(5000-1281);
    let lift = intervention.poses()[51][2]-start_z;
    let slip = intervention.pick_state().unwrap().1;
    let depth = intervention.arm_depth();
    let counts = arm::coupled::Robot::reliability_block(true);
    let passed = lift >= 0.060 && slip < 0.0001 && depth < 0.00005;
    println!("TARGET52_INTERVENTION {}", serde_json::json!({
        "same_native_snapshot_only":true,"prefix_ticks":1280,"suffix_ticks":3720,
        "old05_cold_slip_exact":before_slip,"intervention_slip_m":slip,
        "intervention_lift_m":lift,"intervention_arm_peak_depth_m":depth,
        "normal_block_attempted_accepted":counts,"passed":passed,
        "test_only_angular_block":arm::coupled::Robot::reliability_angular_enabled(),
        "test_only_projected_warm":arm::coupled::Robot::reliability_warm_enabled(),
        "test_only_native_active":arm::coupled::Robot::reliability_active_stats()
    }));
    assert!(passed,"predeclared same-state normal-block intervention failed physical gates");
}

#[test]
#[ignore = "test-only exact original angular-VI block, same physical initial state"]
fn target52_angular_full_cold() {
    arm::coupled::Robot::reliability_angular(true);
    target52_cold_initial_qualification();
}

#[test]
#[ignore = "test-only angular-VI block, same unchanged05 prefix and same-state transition"]
fn target52_angular_same_transition() {
    arm::coupled::Robot::reliability_angular(true);
    target52_same_transition_counterfactual();
}

#[test]
#[ignore = "test-only current normal-only cache projection plus normal block, same1280 prefix"]
fn target52_projected_warm_same_transition() {
    arm::coupled::Robot::reliability_warm(true);
    target52_same_transition_counterfactual();
}

#[test]
#[ignore = "lossless numeric root; set LEGOPHYS_TARGET52_ROOT_SOURCE and ROOT_WITNESS paths"]
fn target52_original_root_one_native_sweep() {
    let source=std::env::var("LEGOPHYS_TARGET52_ROOT_SOURCE").unwrap();
    let witness=std::env::var("LEGOPHYS_TARGET52_ROOT_WITNESS").unwrap();
    let source:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source).unwrap()).unwrap();
    let witness:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(witness).unwrap()).unwrap();
    let (mut storage,_) = initial_world();
    storage.robot.as_mut().unwrap().reliability_root(&source,&witness);
}

#[test]
#[ignore = "test-only Rust active charts; set LEGOPHYS_ACTIVE_CHART_CONTROLS directory"]
fn target52_native_active_chart_controls() {
    let root=std::env::var("LEGOPHYS_ACTIVE_CHART_CONTROLS").unwrap();
    let root=std::path::Path::new(&root);
    for case in ["original","permuted_all_rows","rotated_world","symmetric_noop"] {
        let source:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(root.join(format!("{case}-source.json"))).unwrap()).unwrap();
        let comparison:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(root.join(format!("{case}-witness.json"))).unwrap()).unwrap();
        let (mut storage,_) = initial_world();
        println!("NATIVE_CHART_CASE {case}");
        storage.robot.as_mut().unwrap().reliability_native_chart(&source,&comparison);
    }
}

#[test]
#[ignore = "test-only Rust charts from BOTH original prelocal states"]
fn target52_native_active_prelocal_controls() {
    let root=std::env::var("LEGOPHYS_ACTIVE_CHART_PRELOCAL").unwrap();
    let compare=std::env::var("LEGOPHYS_ACTIVE_CHART_CONTROLS").unwrap();
    let root=std::path::Path::new(&root);
    let comparison:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(&compare).join("original-witness.json")).unwrap()).unwrap();
    let mut failures=Vec::new();
    for case in ["baseline-1280-pre_local.json","normal_block-1280-pre_local.json"] {
        let source:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(root.join(case)).unwrap()).unwrap();
        let (mut storage,_) = initial_world();println!("NATIVE_PRELOCAL_CASE {case}");
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            storage.robot.as_mut().unwrap().reliability_native_chart(&source,&comparison)));
        println!("NATIVE_PRELOCAL_RESULT {case} {}",if result.is_ok(){"PASS"}else{"FAIL"});
        if result.is_err(){failures.push(case);}
    }
    assert!(failures.is_empty(),"predeclared prelocal population failed: {failures:?}");
}

#[test]
#[ignore = "test-only active local solver, all calls charged to existing256 budget"]
fn target52_native_active_full_cold() {
    arm::coupled::Robot::reliability_active_configure(true);
    target52_cold_initial_qualification();
}

#[test]
#[ignore = "test-only active local solver, exact unchanged05 prefix; no physical gate waiver"]
fn target52_native_active_same_transition() {
    arm::coupled::Robot::reliability_active_configure(true);
    target52_same_transition_counterfactual();
}

#[test]
#[ignore = "test-only multiplier charts: all4controls plus BOTH prelocal starts"]
fn target52_native_multiplier_chart_controls() {
    let root=std::env::var("LEGOPHYS_ACTIVE_CHART_CONTROLS").unwrap();
    let prelocal=std::env::var("LEGOPHYS_ACTIVE_CHART_PRELOCAL").unwrap();
    let root=std::path::Path::new(&root);let prelocal=std::path::Path::new(&prelocal);
    let mut cases=Vec::new();
    for case in ["original","permuted_all_rows","rotated_world","symmetric_noop"] {
        cases.push((case.to_owned(),root.join(format!("{case}-source.json")),root.join(format!("{case}-witness.json"))));
    }
    for case in ["baseline-1280-pre_local.json","normal_block-1280-pre_local.json"] {
        cases.push((case.to_owned(),prelocal.join(case),root.join("original-witness.json")));
    }
    let mut failures=Vec::new();
    for (case,source,comparison) in cases {
        let source:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source).unwrap()).unwrap();
        let comparison:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(comparison).unwrap()).unwrap();
        let (mut storage,_) = initial_world();println!("NATIVE_MULTIPLIER_CASE {case}");
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            storage.robot.as_mut().unwrap().reliability_native_multiplier_chart(&source,&comparison)));
        println!("NATIVE_MULTIPLIER_RESULT {case} {}",if result.is_ok(){"PASS"}else{"FAIL"});
        if result.is_err(){failures.push(case);}
    }
    assert!(failures.is_empty(),"declared multiplier population failed: {failures:?}");
}

#[test]
#[ignore = "test-only exact-law dual multipliers, existing256local budget"]
fn target52_native_multiplier_full_cold() {
    arm::coupled::Robot::reliability_active_configure(true);
    arm::coupled::Robot::reliability_active_multiplier(true);
    target52_cold_initial_qualification();
}

#[test]
#[ignore = "test-only dual multipliers, exact unchanged05prefix, unchanged physical gates"]
fn target52_native_multiplier_same_transition() {
    arm::coupled::Robot::reliability_active_configure(true);
    arm::coupled::Robot::reliability_active_multiplier(true);
    target52_same_transition_counterfactual();
}

#[test]
#[ignore = "ONE original nativePGS path per frozen13-case cohort; no chart-prefix search"]
fn original_pgs_single_path_cohort() {
    let source=std::env::var("LEGOPHYS_PGS_TRACE_SOURCES").unwrap();
    let output=std::env::var("LEGOPHYS_PGS_TRACE_OUTPUT").unwrap();
    let source=std::path::Path::new(&source);let output=std::path::Path::new(&output);
    std::fs::create_dir(output).expect("new immutable PGS diagnostic output directory");
    for name in ["original","permuted_all_rows","rotated_world","symmetric_noop",
        "baseline-1280-pre_local","normal_block-1280-pre_local",
        "analytic_normal_loaded","analytic_separating_cached","analytic_coulomb_slide",
        "analytic_angular_stick","analytic_angular_roll_twist","analytic_speculative_normal","analytic_offcentre_stick"] {
        let packet:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join(format!("{name}-source.json"))).unwrap()).unwrap();
        let (mut storage,_) = initial_world();
        storage.robot.as_mut().unwrap().reliability_original_pgs_trace(&packet,&output.join(format!("{name}-trace.json")));
    }
}

#[test]
#[ignore = "Frozen combined torsion-stick/active finite modes; unchanged33numericpackets"]
fn geometry_torsion_active_frozen_cohort() {
    let source=std::env::var("LEGOPHYS_GEOMETRY_TORSION_SOURCES").unwrap();
    let output=std::env::var("LEGOPHYS_GEOMETRY_TORSION_OUTPUT").unwrap();
    let source=std::path::Path::new(&source);let output=std::path::Path::new(&output);
    std::fs::create_dir(output).expect("new immutable frozen torsion-mode directory");
    let manifest:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join("population.json")).unwrap()).unwrap();
    let cases=manifest["cases"].as_array().unwrap();assert_eq!(cases.len(),33);
    let mut failures=Vec::new();
    for case in cases {
        let name=case["name"].as_str().unwrap();let kind=case["kind"].as_str().unwrap();
        let packet:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join(format!("{name}-source.json"))).unwrap()).unwrap();
        let (mut storage,_) = initial_world();println!("GEOMETRY_TORSION_CASE {name} {kind}");
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let robot=storage.robot.as_mut().unwrap();let path=output.join(format!("{name}-report.json"));
            if kind=="positive" {robot.reliability_geometry_all_modes(&packet,&path)}
            else {
                let r=robot.reliability_geometry_all_boundary(&packet,&path);
                !r["candidate_returned"].as_bool().unwrap()
                    && r["structural_eligible"]==case["expected_structural"]
                    && r["geometry_applicable"]==false
                    && r["mode_calls"]==case["expected_mode_calls"]
                    && r["mode_traces"].as_array().unwrap().iter().all(|t|t["calls"]==1)
            }
        }));
        if !matches!(result,Ok(true)){failures.push(name.to_owned());}
    }
    assert!(failures.is_empty(),"frozen33case torsion mode population failed: {failures:?}");
}

#[test]
#[ignore = "Frozen20 independent geometry-law falsifiers; no World integration"]
fn geometry_independent_falsifier_cohort() {
    let source=std::env::var("LEGOPHYS_GEOMETRY_FALSIFIER_SOURCES").unwrap();
    let output=std::env::var("LEGOPHYS_GEOMETRY_FALSIFIER_OUTPUT").unwrap();
    let source=std::path::Path::new(&source);let output=std::path::Path::new(&output);
    std::fs::create_dir(output).expect("new immutable frozen falsifier directory");
    let manifest:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join("population.json")).unwrap()).unwrap();
    let cases=manifest["cases"].as_array().unwrap();assert_eq!(cases.len(),20);
    let mut failures=Vec::new();
    for case in cases {
        let name=case["name"].as_str().unwrap();let kind=case["kind"].as_str().unwrap();
        let packet:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join(format!("{name}-source.json"))).unwrap()).unwrap();
        let (mut storage,_) = initial_world();println!("GEOMETRY_FALSIFIER_CASE {name} {kind}");
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let robot=storage.robot.as_mut().unwrap();let path=output.join(format!("{name}-report.json"));
            if kind=="positive" {robot.reliability_geometry_linear_modes(&packet,&path)}
            else {
                let r=robot.reliability_geometry_boundary(&packet,&path,kind=="law_rejection");
                !r["candidate_returned"].as_bool().unwrap()
                    && r["structural_eligible"]==case["expected_structural"]
                    && r["geometry_applicable"]==case["expected_geometry_applicable"]
                    && r["mode_calls"]==case["expected_mode_calls"]
            }
        }));
        if !matches!(result,Ok(true)){failures.push(name.to_owned());}
    }
    assert!(failures.is_empty(),"frozen20case independent geometry population failed: {failures:?}");
}

#[test]
#[ignore = "Frozen finite geometry-linear modes; same13cases; original law and native check"]
fn geometry_linear_modes_frozen_cohort() {
    let source=std::env::var("LEGOPHYS_PGS_TRACE_SOURCES").unwrap();
    let output=std::env::var("LEGOPHYS_GEOMETRY_OUTPUT").unwrap();
    let source=std::path::Path::new(&source);let output=std::path::Path::new(&output);
    std::fs::create_dir(output).expect("new immutable frozen geometry output directory");
    let mut failures=Vec::new();
    for name in ["original","permuted_all_rows","rotated_world","symmetric_noop",
        "baseline-1280-pre_local","normal_block-1280-pre_local",
        "analytic_normal_loaded","analytic_separating_cached","analytic_coulomb_slide",
        "analytic_angular_stick","analytic_angular_roll_twist","analytic_speculative_normal","analytic_offcentre_stick"] {
        let packet:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join(format!("{name}-source.json"))).unwrap()).unwrap();
        let (mut storage,_) = initial_world();println!("GEOMETRY_CASE {name}");
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            storage.robot.as_mut().unwrap().reliability_geometry_linear_modes(&packet,&output.join(format!("{name}-report.json")))));
        if !matches!(result,Ok(true)){failures.push(name);}
    }
    assert!(failures.is_empty(),"frozen13case geometry-linear population failed: {failures:?}");
}

#[test]
#[ignore = "FrozenONE64PGS-to-chart hybrid, same13cases, TOTALwork256includingnativecheck"]
fn pgs_chart_hybrid_frozen_cohort() {
    let source=std::env::var("LEGOPHYS_PGS_TRACE_SOURCES").unwrap();
    let output=std::env::var("LEGOPHYS_HYBRID_OUTPUT").unwrap();
    let source=std::path::Path::new(&source);let output=std::path::Path::new(&output);
    std::fs::create_dir(output).expect("new immutable frozen hybrid output directory");
    let mut failures=Vec::new();
    for name in ["original","permuted_all_rows","rotated_world","symmetric_noop",
        "baseline-1280-pre_local","normal_block-1280-pre_local",
        "analytic_normal_loaded","analytic_separating_cached","analytic_coulomb_slide",
        "analytic_angular_stick","analytic_angular_roll_twist","analytic_speculative_normal","analytic_offcentre_stick"] {
        let packet:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(source.join(format!("{name}-source.json"))).unwrap()).unwrap();
        let (mut storage,_) = initial_world();println!("HYBRID_CASE {name}");
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            storage.robot.as_mut().unwrap().reliability_pgs_chart_hybrid(&packet,&output.join(format!("{name}-report.json")))));
        if !matches!(result,Ok(true)){failures.push(name);}
    }
    assert!(failures.is_empty(),"frozen13case hybrid population failed: {failures:?}");
}
