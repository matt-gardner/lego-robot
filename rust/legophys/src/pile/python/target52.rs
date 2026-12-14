//! Test-only original04 cold control; no solver/dynamics changes.
use super::*;

#[test]
#[ignore = "5000-tick original04 cold control; set pinned robot XML and numeric fixture paths"]
fn target52_cold_initial_qualification() {
    let path = std::env::var("LEGOPHYS_TARGET52_FIXTURE").unwrap();
    let fixture: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(fixture["schema"],"legophys-target52-cold-initial-v1");
    let initial=&fixture["initial"];
    let robot_path=std::env::var("LEGOPHYS_TARGET52_ROBOT").unwrap();
    let mut w=World::primitive_3001();
    assert_eq!(w.dt,initial["dt_s"].as_f64().unwrap());
    let poses:Vec<[f64;7]>=serde_json::from_value(initial["poses_m_wxyz"].clone()).unwrap();
    let velocities:Vec<[f64;6]>=serde_json::from_value(initial["velocities_m_s_rad_s"].clone()).unwrap();
    assert_eq!((poses.len(),velocities.len()),(100,100));
    for (p,v) in poses.iter().zip(&velocities) {
        let q=Quaternion::new(p[3],p[4],p[5],p[6]);
        assert!((q.norm_squared()-1.).abs()<1e-12);
        w.poses.push(Isometry3::from_parts((V::new(p[0],p[1],p[2])*1000.).into(),UnitQuaternion::new_unchecked(q)));
        w.bodies.push(Body { velocity:V::new(v[0],v[1],v[2])*1000.,spin:V::new(v[3],v[4],v[5]),inverse_mass:1.,inverse_inertia:M::zeros() });
    }
    w.tick=initial["tick"].as_u64().unwrap();
    w.robot=Some(arm::coupled::Robot::from_reliability_fixture(std::path::Path::new(&robot_path),&w.poses,&w.shape,initial));
    assert!(w.cache.is_empty());
    assert_eq!(w.pick_state(),Some((52,0.)));
    let arms:Vec<[f64;7]>=serde_json::from_value(initial["arm_poses_m_wxyz"].clone()).unwrap();
    let max_initial_arm_error=w.arm_poses().iter().flatten().zip(arms.iter().flatten()).map(|(a,b)|(a-b).abs()).fold(0.,f64::max);
    assert!(max_initial_arm_error<1e-13);
    let start_z=w.poses()[51][2];
    w.step(5000);
    let lift=w.poses()[51][2]-start_z;
    let slip=w.pick_state().unwrap().1;
    let depth=w.arm_depth();
    let passed=lift>=0.060 && slip<0.0001 && depth<0.00005;
    println!("TARGET52_COLD {}",serde_json::json!({"target":52,"ticks":5000,"initial_tick":2700,"initial_bodies":100,"initial_cache":"empty, not original warm continuation","lift_m":lift,"slip_m":slip,"arm_peak_depth_m":depth,"max_initial_arm_error":max_initial_arm_error,"passed":passed}));
    assert!(passed);
}
