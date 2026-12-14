use super::*;
use rapier3d::{
    na::{Isometry3, Quaternion, UnitQuaternion},
    parry::{
        bounding_volume::BoundingVolume,
        query::{
            ContactManifold, ContactManifoldsWorkspace, DefaultQueryDispatcher,
            PersistentQueryDispatcher,
        },
        shape::SharedShape,
    },
};
use serde_json::Value;
use std::{collections::BTreeMap, time::Instant};

#[derive(Default)]
struct Pair {
    manifolds: Vec<ContactManifold<(), V>>,
    workspace: Option<ContactManifoldsWorkspace>,
}

pub fn replay(shape: SharedShape, tape: Value) {
    let table = SharedShape::cuboid(400., 400., 10.);
    let mass = shape.mass_properties(1.);
    let center = mass.local_com.cast::<f64>();
    let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
    let mut poses = vec![Isometry3::<f64>::translation(0., 0., -13.)];
    let mut bodies = vec![Body {
        velocity: V::zeros(),
        spin: V::zeros(),
        inverse_mass: 0.,
        inverse_inertia: M::zeros(),
    }];
    let mut cache = BTreeMap::<(usize, usize), Pair>::new();
    let mut events = tape["events"].as_array().unwrap().iter().peekable();
    let mut initial = Vec::new();
    let mut drift = [0f64; 100];
    let mut depth = 0f32;
    let mut timer = Instant::now();
    let dt = 0.002;
    let hold = (tape["events"].as_array().unwrap().last().unwrap()["simulation_time_s"]
        .as_f64()
        .unwrap()
        / dt)
        .round() as usize
        + 1500;
    for step in 0..=hold + 5000 {
        while events
            .peek()
            .is_some_and(|e| e["simulation_time_s"].as_f64().unwrap() / dt <= step as f64 + 0.5)
        {
            for p in events.next().unwrap()["placements"].as_array().unwrap() {
                let v: [f64; 3] = serde_json::from_value(p["position_m"].clone()).unwrap();
                let [w, x, y, z]: [f64; 4] =
                    serde_json::from_value(p["quaternion"].clone()).unwrap();
                poses.push(Isometry3::from_parts(
                    (V::from(v) * 1000.).into(),
                    UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
                ));
                bodies.push(Body {
                    velocity: V::zeros(),
                    spin: V::zeros(),
                    inverse_mass: 1.,
                    inverse_inertia: inertia,
                });
            }
        }
        if step == hold {
            assert_eq!(poses.len(), 101);
            println!("drop+settle {} s / {:?}", step as f64 * dt, timer.elapsed());
            initial = poses.clone();
            timer = Instant::now();
        }
        let sample = step >= hold && (step - hold) % 25 == 0;
        let mut contacts = Vec::new();
        let mut slots = Vec::new();
        let mut corrections = vec![V::zeros(); poses.len()];
        let shape_at = |i| if i == 0 { &table } else { &shape };
        let transforms: Vec<_> = poses.iter().map(|p| p.cast::<f32>()).collect();
        let bounds: Vec<_> = transforms
            .iter()
            .enumerate()
            .map(|(i, p)| shape_at(i).compute_aabb(p).loosened(0.01))
            .collect();
        cache.retain(|&(a, b), _| bounds[a].intersects(&bounds[b]));
        for b in 1..poses.len() {
            if sample {
                drift[b - 1] = drift[b - 1]
                    .max((poses[b].translation.vector - initial[b].translation.vector).norm());
            }
            bodies[b].velocity.z -= 9810. * dt;
            let rot = poses[b].rotation.to_rotation_matrix();
            bodies[b].inverse_inertia = rot * inertia * rot.inverse();
            for a in 0..b {
                if !bounds[a].intersects(&bounds[b]) {
                    continue;
                }
                let pair = cache.entry((a, b)).or_default();
                DefaultQueryDispatcher
                    .contact_manifolds(
                        &transforms[a].inv_mul(&transforms[b]),
                        shape_at(a).as_ref(),
                        shape.as_ref(),
                        0.02,
                        &mut pair.manifolds,
                        &mut pair.workspace,
                    )
                    .unwrap();
                let mut deepest = 0.;
                let mut push = V::zeros();
                for (mi, m) in pair.manifolds.iter_mut().enumerate() {
                    let local = m.subshape_pos1.unwrap_or_default();
                    let n = (poses[a].rotation * (local.rotation * m.local_n1).cast::<f64>())
                        .normalize();
                    for (pi, p) in m.points.iter_mut().enumerate() {
                        if p.dist > 0.005 {
                            p.data = V::zeros();
                            continue;
                        }
                        if sample {
                            depth = depth.max(-p.dist);
                        }
                        if -p.dist > deepest {
                            deepest = -p.dist;
                            push = n * ((deepest as f64 - 0.005).clamp(0., 0.5) * 0.3);
                        }
                        let point = poses[a] * (local * p.local_p1).cast::<f64>();
                        contacts.push(Contact {
                            pair: [a, b],
                            arms: [point - poses[a] * center, point - poses[b] * center],
                            normal: n,
                            friction: if a == 0 { 1. } else { 0.5 },
                            impulse: p.data,
                        });
                        slots.push(((a, b), mi, pi));
                    }
                }
                let shift = push / (1. + bodies[a].inverse_mass);
                corrections[b] += shift;
                corrections[a] -= shift;
            }
        }
        if step == hold + 5000 {
            break;
        }
        solve(&mut bodies, &mut contacts, 24, 1e-6);
        for (c, (key, mi, pi)) in contacts.iter().zip(slots) {
            cache.get_mut(&key).unwrap().manifolds[mi].points[pi].data = c.impulse;
        }
        for i in 1..poses.len() {
            let com = poses[i] * center + bodies[i].velocity * dt + corrections[i];
            poses[i].rotation =
                UnitQuaternion::from_scaled_axis(bodies[i].spin * dt) * poses[i].rotation;
            poses[i].translation.vector = com.coords - poses[i].rotation * center.coords;
            assert!(
                com.z.is_finite() && com.z > -20.,
                "lost brick {i} step {step}"
            );
        }
    }
    drift.sort_by(f64::total_cmp);
    println!(
        "awake hold {:?}; p50/90/95/max mm {:?}; >0.1 {}; depth mm {}",
        timer.elapsed(),
        [49, 89, 94, 99].map(|i| drift[i]),
        drift.iter().filter(|&&x| x > 0.1).count(),
        depth
    );
}
