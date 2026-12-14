//! Cold-cache reconstruction of the ORIGINAL target52 physical initial state.
//! This is not a foreign snapshot loader or original warm-cache continuation.
use super::*;

#[test]
#[ignore = "5000-tick qualification; set LEGOPHYS_TARGET52_ROBOT to the pinned original so101.xml"]
fn target52_cold_initial_qualification() {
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
        "gate":{"min_lift_m":0.060,"max_slip_m":0.0001,"max_arm_depth_m":0.00005}
    }));
    // Do not turn a task FAIL into a test PASS: qualification requires all gates.
    assert!(passed, "unchanged target52 cold-initial physical gates failed");
}
