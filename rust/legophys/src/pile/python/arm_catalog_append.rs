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
    let world=scene::load(&xml,&desc).unwrap(); // AFTER uses public admission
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
        if k<8 {last=world.step_inner(1);}
    }
    assert_eq!(world.tick,8);
}
fn manifest(kind:&str)->String {
    let pose=json!({"xyz":[0.,0.,0.],"quat":[1.,0.,0.,0.]});
    let shape=match kind {
        "box"=>json!({"kind":"box","pose":pose,"half_extents_m":[0.0012,0.0014,0.0016]}),
        "cylinder"=>json!({"kind":"cylinder","pose":pose,"radius_m":0.0012,"half_length_m":0.0015}),
        "convex_hull"=>json!({"kind":"convex_hull","pose":pose,"vertices_m":[[-0.002,-0.002,-0.002],[0.002,-0.002,-0.002],[0.,0.002,-0.002],[0.,0.,0.002]]}),
        _=>json!({"kind":"annular_tube","axis":"+Z","pose":pose,"outer_radius_m":0.0024,"inner_radius_m":0.0016,"half_length_m":0.0008,
            "end_clip_planes":[{"normal":[0.,0.,1.],"offset_m":0.}]})};
    json!({"schema":"rust-catalog-part-v1","schema_version":1,"part_id":format!("append_{kind}"),
        "units":{"length":"m","mass":"kg","inertia":"kg*m^2"},
        "frame":{"up":"+Z","handedness":"right","metres_per_ldu":0.0004,"ldraw_to_body":[[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]},
        "inertial":{"mass_kg":0.00267,"center_of_mass_m":[0.0001,-0.0002,-0.0003],"principal_axes_wxyz":[(0.15f64).cos(),0.,0.,(0.15f64).sin()],
            "diagonal_kg_m2":[2e-8,3e-8,4e-8],"model":"test_authoritative_supplied"},
        "material":{"density_kg_m3":1050.,"friction":0.5,"measured":false},"shapes":[shape],"provenance":{"test":"atomic arm catalog append"}}).to_string()
}
fn physics(w:&World)->Value {
    json!({"q":bits(w.joints().unwrap()),"dq":bits(w.joint_velocities().unwrap()),
        "frames":w.arm_poses().into_iter().map(bits).collect::<Vec<_>>(),
        "rates":w.arm_velocities().into_iter().map(bits).collect::<Vec<_>>(),"tick":w.tick,"robot_step":w.robot_step,"dt":bits([w.dt])})
}
fn prefix(w:&World,count:usize)->Value {
    json!({"names":&w.body_names[..count],"qpos_offsets":&w.qpos_offsets,
        "poses":w.poses().into_iter().take(count).map(bits).collect::<Vec<_>>(),
        "bodies":w.bodies.iter().skip(1).take(count).map(|b|bits(b.velocity.iter().chain(b.spin.iter()).copied().chain([b.inverse_mass]).chain(b.inverse_inertia.iter().copied()))).collect::<Vec<_>>(),
        "parts":w.parts.iter().take(count).map(|p|json!({"center":bits(p.center.coords.iter().copied()),"inertia":bits(p.inverse_inertia.iter().copied()),"friction":bits([p.friction]),"metadata":&p.annuli})).collect::<Vec<_>>()})
}
fn check_appends(mut w:World) {
    let old=w.parts.len();let original=prefix(&w,old);let robot=physics(&w);let offsets=w.qpos_offsets.clone();
    let shapes=w.parts.iter().map(|p|p.shape.clone()).collect::<Vec<_>>();
    for (i,kind) in ["box","cylinder","convex_hull","annular_tube"].iter().enumerate() {
        let text=manifest(kind);let supplied:Value=serde_json::from_str(&text).unwrap();let p=&supplied["inertial"];
        let id=catalog::append(&mut w,&text,[0.4+i as f64*0.01,0.4,0.4],[1.,0.,0.,0.]).unwrap();
        assert_eq!(id,old+i+1);assert_eq!(w.parts.len()+1,w.poses.len());assert_eq!(w.bodies.len(),w.poses.len());assert_eq!(w.body_names.len()+1,w.poses.len());
        assert_eq!(physics(&w),robot);assert_eq!(prefix(&w,old),original);assert_eq!(w.qpos_offsets,offsets);
        for (j,shape) in shapes.iter().enumerate() {assert!(std::ptr::eq(shape.as_ref(),w.parts[j].shape.as_ref()));}
        let unit=arm::coupled::BRICK_KG;assert_eq!(w.bodies[id].inverse_mass.to_bits(),(unit/p["mass_kg"].as_f64().unwrap()).to_bits());
        let q=&p["principal_axes_wxyz"];
        let r=UnitQuaternion::new_normalize(Quaternion::new(q[0].as_f64().unwrap(),q[1].as_f64().unwrap(),q[2].as_f64().unwrap(),q[3].as_f64().unwrap())).to_rotation_matrix();
        let inv=r*M::from_diagonal(&V::from(std::array::from_fn::<_,3,_>(|j|unit*1e-6/p["diagonal_kg_m2"][j].as_f64().unwrap())))*r.inverse();
        for j in 0..3 {assert_eq!(w.parts[id-1].center[j].to_bits(),(p["center_of_mass_m"][j].as_f64().unwrap()*1000.).to_bits());
            for k in 0..3 {assert_eq!(w.parts[id-1].inverse_inertia[(j,k)].to_bits(),inv[(j,k)].to_bits());}}
    }
    let count=w.parts.len();let all=prefix(&w,count);let signature=physics(&w);
    for (text,xyz,quat) in [("{}".to_string(),[0.,0.,0.],[1.,0.,0.,0.]),(manifest("box"),[f64::NAN,0.,0.],[1.,0.,0.,0.]),(manifest("box"),[0.,0.,0.],[0.;4])] {
        assert!(catalog::append(&mut w,&text,xyz,quat).is_err());
        assert_eq!(w.parts.len(),count);assert_eq!(w.poses.len(),count+1);assert_eq!(w.bodies.len(),count+1);
        assert_eq!(prefix(&w,count),all);assert_eq!(physics(&w),signature);
    }
    w.configure_settlement(1.,0.0001).unwrap();assert_eq!(w.tick,0);
}
#[test]
fn pure_atomic_catalog_append_to_robot_only_world() {check_appends(fixture());}
#[test]
fn pure_atomic_catalog_append_preserves_existing_mjcf_body() {
    pyo3::prepare_freethreaded_python();
    let root=std::path::PathBuf::from(std::env::var("ARM_APPEND_FIXTURE").unwrap());
    let xml=std::fs::read_to_string(root.join("arm-with-placeholder.xml")).unwrap();
    let desc=std::fs::read_to_string(root.join("compiled-with-mjcf-body.json")).unwrap();
    let w=scene::load(&xml,&desc).unwrap();assert_eq!(w.parts.len(),1);check_appends(w);
}
