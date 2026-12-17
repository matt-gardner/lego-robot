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
    params.length_unit = s["length_unit"].as_f64().unwrap_or(0.001);
    // Lego scale by default: Rapier's 30 Hz metre-scale contact softness sinks 16 mm boxes ~1 mm;
    // 700 Hz, 8 solver iterations, length_unit 1 mm: 3-stack sink 0.009 mm, 10-stack 0.06 mm, stable
    // (1000 Hz jitters a 10-stack at dt 2 ms; <=300 Hz lets it collapse). See ORACLE_SCALE.md.
    params.contact_natural_frequency = s["contact_hz"].as_f64().unwrap_or(700.0);
    params.num_solver_iterations = 8;
    if let Some(e) = s["allowed_linear_error"].as_f64() {
        params.normalized_allowed_linear_error = e;
    }
    if let Some(v) = s["max_corrective_velocity"].as_f64() {
        params.normalized_max_corrective_velocity = v;
    }
    if let Some(n) = s["solver_iterations"].as_u64() {
        params.num_solver_iterations = n as usize;
    }
    if let Some(n) = s["pgs_iterations"].as_u64() {
        params.num_internal_pgs_iterations = n as usize;
    }
    if s["friction_model"].as_str() == Some("coulomb") {
        params.friction_model = FrictionModel::Coulomb;
    }
    if let Some(w) = s["warmstart_coefficient"].as_f64() {
        params.warmstart_coefficient = w;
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
    let mut spawns: Vec<usize> = vec![];
    let mut kins: Vec<Option<Vec<Isometry<Real>>>> = vec![];
    let mut clipped = 0usize;
    for b in s["bodies"].as_array().unwrap() {
        let m = &b["manifest"];
        let fixed = b["fixed"].as_bool().unwrap_or(false);
        // Optional kinematic path: one [x,y,z,qw,qx,qy,qz] target pose per tick (pose after tick k = path[k-1],
        // clamped to the last entry). Used for jaw-on-brick scenes without the arm articulation.
        let kin: Option<Vec<Isometry<Real>>> = b["kinematic_path"].as_array().map(|a| a.iter().map(|p| {
            Isometry::from_parts(Translation::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), p[2].as_f64().unwrap()),
                                 quat(&Value::Array(p.as_array().unwrap()[3..7].to_vec())))
        }).collect());
        let fixed = fixed && kin.is_none();
        let inertial = &m["inertial"];
        let pose = Isometry::from_parts(Translation::from(v3(&b["xyz"])), quat(&b["wxyz"]));
        let builder = if fixed { RigidBodyBuilder::fixed() }
            else if kin.is_some() { RigidBodyBuilder::kinematic_position_based() }
            else { RigidBodyBuilder::dynamic() };
        let spawn_tick = b["spawn_tick"].as_u64().unwrap_or(0) as usize;
        let mut builder = builder.position(pose).can_sleep(false).enabled(spawn_tick == 0);
        if !b["linvel"].is_null() {
            builder = builder.linvel(v3(&b["linvel"]));
        }
        if !b["angvel"].is_null() {
            builder = builder.angvel(v3(&b["angvel"]));
        }
        if !fixed && kin.is_none() {
            builder = builder.additional_mass_properties(MassProperties::with_principal_inertia_frame(
                Point::from(v3(&inertial["center_of_mass_m"])),
                inertial["mass_kg"].as_f64().unwrap(),
                v3(&inertial["diagonal_kg_m2"]),
                quat(&inertial["principal_axes_wxyz"]),
            ));
        }
        let h_body = bodies.insert(builder.build());
        let h = h_body;
        let friction = m["material"]["friction"].as_f64().unwrap();
        for sh in m["shapes"].as_array().unwrap() {
            let local = iso(&sh["pose"]);
            let cb = match sh["kind"].as_str().unwrap() {
                "box" => {
                    let e = v3(&sh["half_extents_m"]);
                    ColliderBuilder::cuboid(e.x, e.y, e.z)
                }
                "sphere" => ColliderBuilder::ball(sh["radius_m"].as_f64().unwrap()),
                // capsule: axis local z (MJCF convention), radius_m + half_length_m
                "capsule" => ColliderBuilder::capsule_z(sh["half_length_m"].as_f64().unwrap(), sh["radius_m"].as_f64().unwrap()),
                "trimesh" => {
                    let pts: Vec<Point<Real>> = sh["vertices_m"].as_array().unwrap().iter().map(|p| Point::from(v3(p))).collect();
                    let idx: Vec<[u32; 3]> = sh["indices"].as_array().unwrap().iter()
                        .map(|t| [t[0].as_u64().unwrap() as u32, t[1].as_u64().unwrap() as u32, t[2].as_u64().unwrap() as u32]).collect();
                    ColliderBuilder::trimesh_with_flags(pts, idx,
                        TriMeshFlags::ORIENTED | TriMeshFlags::MERGE_DUPLICATE_VERTICES | TriMeshFlags::FIX_INTERNAL_EDGES)
                        .expect("trimesh")
                }
                "convex_hull" => {
                    let pts: Vec<Point<Real>> = sh["vertices_m"].as_array().unwrap().iter().map(|p| Point::from(v3(p))).collect();
                    ColliderBuilder::convex_hull(&pts).expect("hull")
                }
                // Manifest cylinders are Z-axial; Rapier cylinders are Y-axial. Clipped cylinders and
                // annular tubes must be pre-converted by oracle_geom.py (bounded-deviation hulls).
                "cylinder" => {
                    if sh["end_clip_planes"].as_array().map_or(false, |c| !c.is_empty()) {
                        panic!("clipped cylinder reached the oracle unconverted; use oracle_geom.convert");
                    }
                    let r = sh["radius_m"].as_f64().unwrap();
                    let h = sh["half_length_m"].as_f64().unwrap();
                    let rot = Isometry::rotation(Vector::x() * std::f64::consts::FRAC_PI_2);
                    colliders.insert_with_parent(
                        ColliderBuilder::cylinder(h, r).position(local * rot).density(0.0).friction(friction)
                            .friction_combine_rule(CoefficientCombineRule::Max).restitution(0.0).build(),
                        h_body, &mut bodies);
                    continue;
                }
                "annular_tube" => panic!("annular_tube reached the oracle unconverted; use oracle_geom.convert"),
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
        spawns.push(spawn_tick);
        kins.push(kin);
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
            if !b.is_enabled() {
                return serde_json::json!([f64::NAN; 13].iter().map(|_| Value::Null).collect::<Vec<_>>());
            }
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
        for (i, &st) in spawns.iter().enumerate() {
            if st == k {
                bodies[handles[i]].set_enabled(true);
            }
        }
        for (i, kp) in kins.iter().enumerate() {
            if let Some(path) = kp {
                if !path.is_empty() {
                    bodies[handles[i]].set_next_kinematic_position(path[(k - 1).min(path.len() - 1)]);
                }
            }
        }
        // Optional gravity ramp (resting-pile oracle start): g scales linearly 0 -> 1 over
        // `gravity_ramp_ticks`, so a pile handed over at rest builds its contact load path
        // (warm starts) instead of collapsing from a zero-impulse start.
        let ramp = s["gravity_ramp_ticks"].as_u64().unwrap_or(0) as f64;
        let g = if ramp > 0.0 { gravity * ((k as f64) / ramp).min(1.0) } else { gravity };
        pipeline.step(&g, &params, &mut islands, &mut broad, &mut narrow, &mut bodies, &mut colliders,
                      &mut ij, &mut mj, &mut ccd, &(), &());
        if k % every == 0 || k == steps {
            record(&bodies, &mut frames, k);
        }
        // Optional contact dump: every manifold touching body index `dump_body`
        // for the first `dump_ticks` ticks (points in world frame).
        if let Some(bi) = s["dump_body"].as_u64() {
            if k <= s["dump_ticks"].as_u64().unwrap_or(10) as usize {
                let h = handles[bi as usize];
                let mut rows = vec![];
                let leaf_of = |c: ColliderHandle| -> (i64, i64, String) {
                    let co = &colliders[c];
                    let b = co.parent();
                    let bi_ = b.map(|p| handles.iter().position(|x| *x == p).map(|i| i as i64).unwrap_or(-1)).unwrap_or(-2);
                    let li = b.map(|p| bodies[p].colliders().iter().position(|x| *x == c).map(|i| i as i64).unwrap_or(-1)).unwrap_or(-1);
                    (bi_, li, format!("{:?}", co.shape().shape_type()))
                };
                for &ch in bodies[h].colliders() {
                    for pair in narrow.contact_pairs_with(ch) {
                        let other = if pair.collider1 == ch { pair.collider2 } else { pair.collider1 };
                        let ob = colliders[other].parent().map(|p| handles.iter().position(|x| *x == p).map(|i| i as i64).unwrap_or(-1)).unwrap_or(-2);
                        let flip = pair.collider1 != ch;
                        let (_, l1, s1) = leaf_of(pair.collider1);
                        let (_, l2, s2) = leaf_of(pair.collider2);
                        for m in &pair.manifolds {
                            let n = m.data.normal;
                            let ns = m.data.solver_contacts.len();
                            let pos1 = colliders[pair.collider1].position();
                            for (pi, p) in m.points.iter().enumerate() {
                                let w = pos1 * p.local_p1;
                                rows.push(serde_json::json!({"other": ob, "flip": flip, "normal": [n.x, n.y, n.z], "point": [w.x, w.y, w.z],
                                    "dist": p.dist, "i": pi, "n_solver": ns, "n_points": m.points.len(),
                                    "leaf1": l1, "shape1": s1, "leaf2": l2, "shape2": s2,
                                    "fid1": format!("{:?}", p.fid1), "fid2": format!("{:?}", p.fid2),
                                    "impulse": p.data.impulse, "tangent_impulse": [p.data.tangent_impulse.x, p.data.tangent_impulse.y]}));
                            }
                        }
                    }
                }
                eprintln!("{}", serde_json::json!({"tick": k, "rows": rows}));
            }
        }
    }
    println!("{}", serde_json::json!({"engine": "rapier3d-f64 0.29.0", "ignored_clip_shapes": clipped, "frames": frames}));
}
