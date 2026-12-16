//! Test-only three-slot dry-friction adapter; actual engine API/Robot paths.
use super::*;
use crate::arm::{coupled::Robot,dry_friction,revolute::{RevoluteJoint,RevoluteSpec}};
use serde_json::{json,Value};
use std::io::Write;
fn emit(f:&mut std::fs::File,v:Value) {
    serde_json::to_writer(&mut *f,&v).unwrap();f.write_all(b"\n").unwrap();f.flush().unwrap();
}
#[test]
#[ignore="ONE frozen dry-friction three-slot paired run only"]
fn reference_dry_friction_paired() {
    let original:Value=serde_json::from_slice(&std::fs::read(std::env::var("DRY_ORIGINAL_SPEC").unwrap()).unwrap()).unwrap();
    let spec:Value=serde_json::from_slice(&std::fs::read(std::env::var("DRY_SPEC").unwrap()).unwrap()).unwrap();
    assert_eq!(spec["schema"],"legophys-dry-friction-v1");
    assert_eq!(spec["dt_s"].as_f64().unwrap(),0.002);
    assert_eq!(spec["frictionloss_Nm"].as_f64().unwrap(),0.052);
    let slots=spec["slots"].as_array().unwrap();assert_eq!(slots.len(),3);
    assert_eq!(slots.iter().map(|s|s["steps"].as_u64().unwrap()).sum::<u64>(),450);
    let mut f=std::fs::OpenOptions::new().create_new(true).write(true).open(std::env::var("DRY_OUTPUT").unwrap()).unwrap();
    for (index,slot) in slots.iter().enumerate() {
        let name=slot["id"].as_str().unwrap();let n=slot["steps"].as_u64().unwrap() as usize;
        emit(&mut f,json!({"slot":name,"event":"begin","declared_steps":n}));
        if index<2 {
            assert_eq!(n,200);
            let h=&original["hinge"];
            let setup=RevoluteSpec{mass_kg:h["mass_kg"].as_f64().unwrap(),
                com_m:std::array::from_fn(|i|h["com_m"][i].as_f64().unwrap()),
                tensor_kg_m2:std::array::from_fn(|r|std::array::from_fn(|c|h["tensor_kg_m2"][r][c].as_f64().unwrap())),
                axis:std::array::from_fn(|i|h["axis"][i].as_f64().unwrap()),
                armature_kg_m2:0.,damping_nm_s_per_rad:0.,frictionloss_nm:0.052};
            let mut joint=RevoluteJoint::new(setup,slot["q0_rad"].as_f64().unwrap(),0.).unwrap();
            dry_friction::observe(true);
            let (q,dq)=joint.state();emit(&mut f,json!({"slot":name,"step":0,"q":[q],"dq":[dq]}));
            for k in 0..n {
                joint.step(0.,0.002).unwrap();
                let (q,dq)=joint.state();let observed=dry_friction::take_observation();
                emit(&mut f,json!({"slot":name,"step":k+1,"q":[q],"dq":[dq],"joint_friction":observed}));
            }
            dry_friction::observe(false);
        } else {
            assert_eq!(name,"arm");assert_eq!(n,50);
            let xml=std::fs::read_to_string(std::env::var("DRY_ROBOT_XML").unwrap()).unwrap();
            let model=crate::arm::Arm::load(&xml);
            let bound=model.reference_friction_bound();assert_eq!(bound,0.052);
            // Match ALL unchanged legacy properties before restoring canonical F.
            let model=model.reference_with_friction(0.);
            assert!(super::reference_suite::same_fixture(&model.reference_fixture(),&original["robot"]));
            let model=model.reference_with_friction(bound);
            let c=&original["cases"][4];
            let q: [f64;6]=std::array::from_fn(|i|c["q0_rad"][i].as_f64().unwrap());
            let u: [f64;6]=std::array::from_fn(|i|c["command_Nm"][i].as_f64().unwrap());
            let sphere=SharedShape::ball(1.);
            let mut robot=Robot::driven(model,Isometry3::identity(),std::array::from_fn(|_|sphere.clone()),q,Default::default());
            let table=SharedShape::cuboid(1000.,1000.,10.);
            let geo=Geometry{table:&table,shape:&sphere,annuli:&crate::collision::SOLID,
                center:rapier3d::na::Point3::origin(),inertia:M::identity(),parts:&[],static_friction:&[],table_annuli:&crate::collision::SOLID,static_parts:None};
            let mut poses=[Isometry3::translation(0.,0.,-10000.)];
            let mut bodies=[Body{velocity:V::zeros(),spin:V::zeros(),inverse_mass:0.,inverse_inertia:M::zeros()}];
            let mut cache=BTreeMap::new();
            dry_friction::observe(true);
            let (q,dq,_)=robot.reference_state();emit(&mut f,json!({"slot":name,"step":0,"q":q,"dq":dq}));
            for k in 0..n {
                let (pre_dq,motor)=robot.reference_command(u);
                advance_scene(&geo,&mut poses,&mut bodies,&mut cache,0.002,V::new(0.,0.,-9810.),Some((&mut robot,k as f64*0.002)));
                let (q,dq,rows)=robot.reference_state();assert!(cache.is_empty());
                let observed=dry_friction::take_observation();
                emit(&mut f,json!({"slot":name,"step":k+1,"q":q,"dq":dq,"contact_rows":rows,
                    "pre_dq":pre_dq,"applied_motor_Nm":motor,"joint_friction":observed}));
            }
            dry_friction::observe(false);
        }
        emit(&mut f,json!({"slot":name,"event":"complete","steps":n}));
    }
}
