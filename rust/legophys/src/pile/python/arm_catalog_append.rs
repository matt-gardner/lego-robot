//! #266 fixture + ordinary typed/hex comparison; NEVER restores native World.
use super::*;
use serde_json::{json,Value};
use std::io::Write;
fn bits(v:impl IntoIterator<Item=f64>)->Vec<String> {
    v.into_iter().map(|x|{assert!(x.is_finite());format!("{:016x}",x.to_bits())}).collect()
}
fn fixture()->World {
    pyo3::prepare_freethreaded_python(); // standalone test executable only
    let root=std::path::PathBuf::from(std::env::var("ARM_APPEND_FIXTURE").unwrap());
    let xml=std::fs::read_to_string(root.join("arm-no-free.xml")).unwrap();
    let desc=std::fs::read_to_string(root.join("compiled-robot-only.json")).unwrap();
    scene::ALLOW_EMPTY_FIXTURE.with(|v|v.set(true)); // BEFORE front-door only
    let world=scene::load(&xml,&desc).unwrap();
    scene::ALLOW_EMPTY_FIXTURE.with(|v|v.set(false));
    assert!(world.robot.is_some() && world.parts.is_empty() && world.poses.len()==1 && world.bodies.len()==1);
    world
}
fn state(w:&World,step:usize,last:f32)->Value {
    let q=w.joints().unwrap();let dq=w.joint_velocities().unwrap();
    let static_pose=&w.poses[0];let quat=static_pose.rotation.quaternion();let b=&w.bodies[0];
    json!({"schema":"robot-only-behaviour-hex-v1","step":step,"tick":w.tick,"robot_step":w.robot_step,
        "dt_time":bits([w.dt,w.time()]),"q":bits(q),"dq":bits(dq),
        "arm_poses":w.arm_poses().into_iter().map(bits).collect::<Vec<_>>(),
        "arm_velocities":w.arm_velocities().into_iter().map(bits).collect::<Vec<_>>(),
        "body_poses":w.poses().into_iter().map(bits).collect::<Vec<_>>(),
        "body_velocities":w.velocities().into_iter().map(bits).collect::<Vec<_>>(),
        "static_pose":bits([static_pose.translation.x,static_pose.translation.y,static_pose.translation.z,quat.w,quat.i,quat.j,quat.k]),
        "static_body":bits(b.velocity.iter().chain(b.spin.iter()).copied().chain([b.inverse_mass]).chain(b.inverse_inertia.iter().copied())),
        "arm_depth":bits([w.arm_depth()]),"last_step_depth_f32":format!("{:08x}",last.to_bits()),
        "arm_contacts":w.current_arm_contacts().into_iter().map(|(a,b,g)|(a,b,format!("{:016x}",g.to_bits()))).collect::<Vec<_>>(),
        "self_contacts":w.current_self_contacts().into_iter().map(|(a,b,g)|(a,b,format!("{:016x}",g.to_bits()))).collect::<Vec<_>>(),
        "parts":w.parts.len(),"names":&w.body_names,"qpos_offsets":&w.qpos_offsets,"pile_cache_keys":w.cache.keys().collect::<Vec<_>>()})
}
#[test]
#[ignore="EXACT allocated 8 native ticks per BEFORE/AFTER fresh robot-only construct"]
fn arm_catalog_robot_only_bit_guard() {
    let mut world=fixture();let goal=world.joints().unwrap();world.control(goal).unwrap();
    let mut f=std::fs::OpenOptions::new().create_new(true).write(true).open(std::env::var("ARM_APPEND_OUTPUT").unwrap()).unwrap();
    let mut last=0f32;
    for k in 0..=8 {
        serde_json::to_writer(&mut f,&state(&world,k,last)).unwrap();f.write_all(b"\n").unwrap();f.flush().unwrap();
        if k<8 {last=world.step(1);}
    }
    assert_eq!(world.tick,8);
}
