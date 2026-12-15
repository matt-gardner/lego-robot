//! Test-only Rapier reference: reads a scene JSON on stdin, prints a pose trajectory JSON.
//! Input: {"dt","steps","record_every","solver_iterations","length_unit",
//!         "table":{"half":[..],"center":[..],"friction"},
//!         "bodies":[{"manifest":{rust-catalog-part-v1},"xyz","wxyz","fixed":bool,"linvel"?}]}
//! Friction combine is Max (legophys rule); restitution is zero.
use rapier3d_f64::prelude::*;
use rapier3d_f64::na::{Quaternion, UnitQuaternion};
use serde_json::Value;
use std::io::Read;

fn v3(x: &Value) -> Vector<Real> {
    Vector::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap())
}
fn quat(x: &Value) -> Rotation<Real> {
    UnitQuaternion::from_quaternion(Quaternion::new(
        x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap(), x[3].as_f64().unwrap(),
    ))
}
fn iso(p: &Value) -> Isometry<Real> {
    Isometry::from_parts(Translation::from(v3(&p["xyz"])), quat(&p["quat"]))
}

fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let s: Value = serde_json::from_str(&text).unwrap();
    let dt = s["dt"].as_f64().unwrap_or(0.002);
    let steps = s["steps"].as_u64().unwrap() as usize;
    let every = s["record_every"].as_u64().unwrap_or(steps as u64).max(1) as usize;

    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut params = IntegrationParameters::default();
    params.dt = dt;
    params.length_unit = s["length_unit"].as_f64().unwrap_or(0.01);
    if let Some(n) = s["solver_iterations"].as_u64() {
        params.num_solver_iterations = n as usize;
    }
    let t = &s["table"];
    let table = bodies.insert(RigidBodyBuilder::fixed().translation(v3(&t["center"])).build());
    colliders.insert_with_parent(
        ColliderBuilder::cuboid(t["half"][0].as_f64().unwrap(), t["half"][1].as_f64().unwrap(), t["half"][2].as_f64().unwrap())
            .friction(t["friction"].as_f64().unwrap_or(1.0))
            .friction_combine_rule(CoefficientCombineRule::Max)
            .restitution(0.0)
            .build(),
        table,
        &mut bodies,
    );
    let mut handles = vec![];
    for b in s["bodies"].as_array().unwrap() {
        let m = &b["manifest"];
        let fixed = b["fixed"].as_bool().unwrap_or(false);
        let inertial = &m["inertial"];
        let pose = Isometry::from_parts(Translation::from(v3(&b["xyz"])), quat(&b["wxyz"]));
        let builder = if fixed { RigidBodyBuilder::fixed() } else { RigidBodyBuilder::dynamic() };
        let mut builder = builder.position(pose).can_sleep(false);
        if !b["linvel"].is_null() {
            builder = builder.linvel(v3(&b["linvel"]));
        }
        if !fixed {
            builder = builder.additional_mass_properties(MassProperties::with_principal_inertia_frame(
                Point::from(v3(&inertial["center_of_mass_m"])),
                inertial["mass_kg"].as_f64().unwrap(),
                v3(&inertial["diagonal_kg_m2"]),
                quat(&inertial["principal_axes_wxyz"]),
            ));
        }
        let h = bodies.insert(builder.build());
        let friction = m["material"]["friction"].as_f64().unwrap();
        for sh in m["shapes"].as_array().unwrap() {
            let local = iso(&sh["pose"]);
            let cb = match sh["kind"].as_str().unwrap() {
                "box" => {
                    let e = v3(&sh["half_extents_m"]);
                    ColliderBuilder::cuboid(e.x, e.y, e.z)
                }
                "convex_hull" => {
                    let pts: Vec<Point<Real>> = sh["vertices_m"].as_array().unwrap().iter().map(|p| Point::from(v3(p))).collect();
                    ColliderBuilder::convex_hull(&pts).expect("hull")
                }
                k => panic!("unsupported shape {k}"),
            };
            colliders.insert_with_parent(
                cb.position(local).density(0.0).friction(friction)
                    .friction_combine_rule(CoefficientCombineRule::Max).restitution(0.0).build(),
                h,
                &mut bodies,
            );
        }
        handles.push(h);
    }
    let gravity = Vector::new(0.0, 0.0, -9.81);
    let mut pipeline = PhysicsPipeline::new();
    let mut islands = IslandManager::new();
    let mut broad = DefaultBroadPhase::new();
    let mut narrow = NarrowPhase::new();
    let mut ij = ImpulseJointSet::new();
    let mut mj = MultibodyJointSet::new();
    let mut ccd = CCDSolver::new();
    let mut frames = vec![];
    let record = |bodies: &RigidBodySet, frames: &mut Vec<Value>, tick: usize| {
        let ps: Vec<Value> = handles.iter().map(|h| {
            let b = &bodies[*h];
            let p = b.position();
            let q = p.rotation.quaternion();
            let v = b.linvel();
            let w = b.angvel();
            serde_json::json!([p.translation.x, p.translation.y, p.translation.z, q.w, q.i, q.j, q.k,
                               v.x, v.y, v.z, w.x, w.y, w.z])
        }).collect();
        frames.push(serde_json::json!({"tick": tick, "bodies": ps}));
    };
    record(&bodies, &mut frames, 0);
    for k in 1..=steps {
        pipeline.step(&gravity, &params, &mut islands, &mut broad, &mut narrow, &mut bodies, &mut colliders,
                      &mut ij, &mut mj, &mut ccd, &(), &());
        if k % every == 0 || k == steps {
            record(&bodies, &mut frames, k);
        }
    }
    println!("{}", serde_json::json!({"engine": "rapier3d-f64 0.29.0", "frames": frames}));
}
