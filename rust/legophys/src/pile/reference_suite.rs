//! Isolated, test-only external reference adapters. No replacement integration.
use super::*;
use crate::arm::coupled::{Robot, BRICK_KG};
use serde_json::{json, Value};
use std::{fs::OpenOptions, io::Write, path::PathBuf};

fn exclusive(name: &str) -> std::fs::File {
    OpenOptions::new().write(true).create_new(true).open(
        PathBuf::from(std::env::var("LEGOPHYS_REFERENCE_OUTPUT").unwrap()).join(name)).unwrap()
}
fn emit(f: &mut std::fs::File, value: Value) {
    serde_json::to_writer(&mut *f, &value).unwrap();
    f.write_all(b"\n").unwrap(); f.flush().unwrap();
}
fn vec3(v: &Value) -> V {
    V::from(std::array::from_fn::<_,3,_>(|i|v[i].as_f64().unwrap()))
}
fn matrix(v: &Value) -> M { M::from_fn(|r,c| v[r][c].as_f64().unwrap()) }
pub(super) fn same_fixture(a: &Value, b: &Value) -> bool {
    match (a,b) {
        (Value::Number(x),Value::Number(y)) => (x.as_f64().unwrap()-y.as_f64().unwrap()).abs()<1e-14,
        (Value::Array(x),Value::Array(y)) => x.len()==y.len() && x.iter().zip(y).all(|(a,b)|same_fixture(a,b)),
        (Value::Object(x),Value::Object(y)) => x.len()==y.len() && x.iter().all(|(k,a)|y.get(k).is_some_and(|b|same_fixture(a,b))),
        _ => a==b,
    }
}
fn load() -> Value {
    serde_json::from_slice(&std::fs::read(std::env::var("LEGOPHYS_REFERENCE_SPEC").unwrap()).unwrap()).unwrap()
}
fn validate(s: &Value) {
    assert_eq!(s["schema"], "legophys-external-reference-v1");
    assert_eq!(s["dt_s"].as_f64().unwrap(),0.002);
    assert_eq!(s["cases"].as_array().unwrap().len(),6);
    let mut total=0;
    for (i,c) in s["cases"].as_array().unwrap().iter().enumerate() {
        assert_eq!(c["id"].as_u64().unwrap(),i as u64+1);
        let n=c["steps"].as_u64().unwrap(); assert!(n>0 && n<=1000); total+=n;
    }
    assert!(total<=6000);
}
#[test]
fn reference_suite_pure_schema() {
    let valid=json!({"schema":"legophys-external-reference-v1","dt_s":0.002,
        "cases":(1..=6).map(|id|json!({"id":id,"steps":20})).collect::<Vec<_>>()});
    validate(&valid);
    if std::env::var_os("LEGOPHYS_REFERENCE_SPEC").is_some() {
        let frozen=load();validate(&frozen);
        let xml=std::fs::read_to_string(std::env::var("LEGOPHYS_REFERENCE_ROBOT_XML").unwrap()).unwrap();
        let model=crate::arm::Arm::load(&xml).reference_with_friction(0.);
        assert!(same_fixture(&model.reference_fixture(),&frozen["robot"]),"frozen fixture metadata mismatch");
    }
    let mut bad=valid.clone(); bad["cases"][0]["steps"]=json!(1001);
    assert!(std::panic::catch_unwind(||validate(&bad)).is_err());
    bad=valid.clone();bad["dt_s"]=json!(0.001);
    assert!(std::panic::catch_unwind(||validate(&bad)).is_err());
    bad=valid.clone();bad["cases"][3]["id"]=json!(9);
    assert!(std::panic::catch_unwind(||validate(&bad)).is_err());
    // Unit conversions are dimensionally inverse, no dynamics are run here.
    let kg=0.125; let inertia=0.00005;
    assert!(((BRICK_KG*1e-6/inertia)*(inertia*1e6/BRICK_KG)-1.).abs()<1e-14);
    assert!(((BRICK_KG/kg)*(kg*1000./BRICK_KG)-1000.).abs()<1e-10);
}
#[test]
#[ignore = "fixture export only: zero integration steps"]
fn reference_suite_export_fixture() {
    let xml=std::fs::read_to_string(std::env::var("LEGOPHYS_REFERENCE_ROBOT_XML").unwrap()).unwrap();
    let model=crate::arm::Arm::load(&xml).reference_with_friction(0.);
    emit(&mut exclusive("robot-fixture.json"),model.reference_fixture());
}
#[test]
#[ignore = "ONE allocated frozen external baseline only"]
fn reference_suite_frozen_baseline() {
    let spec=load();validate(&spec);
    let dt=spec["dt_s"].as_f64().unwrap();
    let mut out=exclusive("rust-states.jsonl");
    for c in spec["cases"].as_array().unwrap() {
        let id=c["id"].as_u64().unwrap();let n=c["steps"].as_u64().unwrap() as usize;
        emit(&mut out,json!({"case":id,"event":"begin","declared_steps":n,
            "rust_steps":if id==4{0}else{n}}));
        if id==4 {
            emit(&mut out,json!({"case":4,"event":"gap","reason":"Arm::load requires exactly six hinges; no faithful single-hinge fixture adapter in actual runtime path"}));
            continue;
        }
        if id==5 {
            let xml=std::fs::read_to_string(std::env::var("LEGOPHYS_REFERENCE_ROBOT_XML").unwrap()).unwrap();
            let model=crate::arm::Arm::load(&xml).reference_with_friction(0.);
            assert!(same_fixture(&model.reference_fixture(),&spec["robot"]),"frozen fixture metadata mismatch");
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
            let (q,dq,_)=robot.reference_state();
            emit(&mut out,json!({"case":id,"step":0,"q":q,"dq":dq}));
            for k in 0..n {
                let (pre_dq,applied)=robot.reference_command(u);
                advance_scene(&geo,&mut poses,&mut bodies,&mut cache,dt,V::new(0.,0.,-9810.),Some((&mut robot,k as f64*dt)));
                let (q,dq,rows)=robot.reference_state();
                assert!(cache.is_empty());
                emit(&mut out,json!({"case":id,"step":k+1,"q":q,"dq":dq,
                    "pre_dq":pre_dq,"applied_motor_Nm":applied,"contact_rows":rows}));
            }
        } else {
            let sphere=id==6;
            let half=vec3(&spec["body"]["box_half_m"])*1000.;
            let shape=if sphere {SharedShape::ball((spec["body"]["sphere_radius_m"].as_f64().unwrap()*1000.) as f32)}
                else {SharedShape::cuboid(half.x as f32,half.y as f32,half.z as f32)};
            let table=SharedShape::cuboid(1000.,1000.,10.);
            let inertia=matrix(&spec["body"][if sphere{"sphere_tensor_kg_m2"}else{"box_tensor_kg_m2"}]);
            let inverse_inertia=inertia.try_inverse().unwrap()*(BRICK_KG*1e-6);
            // parts=[] selects existing homogeneous contact path, with mu=max(table1,body.5)=1.
            let geo=Geometry{table:&table,shape:&shape,annuli:&crate::collision::SOLID,
                center:rapier3d::na::Point3::origin(),inertia:inverse_inertia,parts:&[],static_friction:&[],table_annuli:&crate::collision::SOLID,static_parts:None};
            let mut poses=[Isometry3::translation(0.,0.,-10.),Isometry3::translation(0.,0.,c["z0_m"].as_f64().unwrap()*1000.)];
            let mut bodies=[Body{velocity:V::zeros(),spin:V::zeros(),inverse_mass:0.,inverse_inertia:M::zeros()},
                Body{velocity:vec3(&c["v0_m_s"])*1000.,spin:V::zeros(),inverse_mass:BRICK_KG/spec["body"]["mass_kg"].as_f64().unwrap(),inverse_inertia}];
            let mut cache=BTreeMap::new();
            for k in 0..=n {
                let p=poses[1].translation.vector*0.001;let q=poses[1].rotation.quaternion();
                emit(&mut out,json!({"case":id,"step":k,"p":p.as_slice(),
                    "v":(bodies[1].velocity*0.001).as_slice(),"w":bodies[1].spin.as_slice(),
                    "quat":[q.w,q.i,q.j,q.k],"cached_pairs":cache.len()}));
                if k==n {break;}
                let force=vec3(&c["force_N"]);
                bodies[1].apply(V::zeros(),force*(dt*1000./BRICK_KG));
                let torque=c["torque_z_Nm"].as_f64().unwrap();
                let lever=spec["body"]["torque_couple_lever_m"].as_f64().unwrap();
                for sign in [-1.,1.] {
                    bodies[1].apply(V::x()*(sign*lever*1000.),V::y()*(sign*torque/(2.*lever)*dt*1000./BRICK_KG));
                }
                advance_scene(&geo,&mut poses,&mut bodies,&mut cache,dt,vec3(&c["gravity_m_s2"])*1000.,None);
                if id!=6 {assert!(cache.is_empty(),"unexpected no-contact fixture contact");}
            }
        }
        emit(&mut out,json!({"case":id,"event":"complete","steps":n}));
    }
}
