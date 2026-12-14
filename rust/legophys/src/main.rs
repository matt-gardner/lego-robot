use rapier3d::na;
use rapier3d::prelude::*;
use serde_json::Value;
use std::{fs, time::Instant};

fn numbers(s: &str) -> Vec<f32> {
    s.split_whitespace().map(|x| x.parse().unwrap()).collect()
}

fn main() {
    if std::env::args().any(|v| v == "--primitives") {
        let tape = serde_json::from_str(&fs::read_to_string("drops.json").unwrap()).unwrap();
        return legophys::pile::replay(legophys::tube::brick(), tape);
    }
    let xml = fs::read_to_string("model.xml").unwrap();
    let doc = roxmltree::Document::parse(&xml).unwrap();
    let parts: Vec<_> = doc
        .descendants()
        .filter(|n| n.has_tag_name("mesh") && n.attribute("name").unwrap().starts_with("solid"))
        .map(|n| {
            let v = numbers(n.attribute("vertex").unwrap());
            let points: Vec<_> = v.chunks(3).map(|p| Point::from_slice(p) * 1000.).collect();
            (
                Isometry::identity(),
                SharedShape::convex_hull(&points).unwrap(),
            )
        })
        .collect();
    assert_eq!(parts.len(), 61);
    let shape = SharedShape::compound(parts);
    if let Some(path) = std::env::args().skip_while(|s| s != "--grasp").nth(1) {
        return legophys::arm::test_grasp(&fs::read_to_string(path).unwrap(), shape);
    }
    let tape: Value = serde_json::from_str(&fs::read_to_string("drops.json").unwrap()).unwrap();
    if std::env::args().any(|v| v == "--custom") {
        return legophys::pile::replay(shape, tape);
    }
    let mut bodies = RigidBodySet::new();
    let mut cols = ColliderSet::new();
    cols.insert(
        ColliderBuilder::cuboid(400., 400., 10.)
            .translation(vector![0., 0., -13.])
            .friction(1.),
    );
    let mut pipeline = PhysicsPipeline::new();
    let mut islands = IslandManager::new();
    let mut broad = BroadPhaseMultiSap::new();
    let mut narrow = NarrowPhase::new();
    let mut joints = ImpulseJointSet::new();
    let mut multi = MultibodyJointSet::new();
    let mut ccd = CCDSolver::new();
    let awake = std::env::args().any(|v| v == "--awake");
    let mut sleeping = 0;
    let mut params = IntegrationParameters {
        dt: 0.002,
        length_unit: 10.,
        ..Default::default()
    };
    if std::env::args().any(|v| v == "--stiff") {
        params.contact_natural_frequency = 120.;
        params.normalized_allowed_linear_error = 0.0001;
    }
    let mut events = tape["events"].as_array().unwrap().iter().peekable();
    let mut handles = vec![];
    let mut initial = vec![];
    let mut drift = [0f32; 100];
    let mut depth = 0f32;
    let mut timer = Instant::now();
    let hold = (tape["events"].as_array().unwrap().last().unwrap()["simulation_time_s"]
        .as_f64()
        .unwrap()
        * 500.)
        .round() as usize
        + 1500;
    for i in 0..=hold + 5000 {
        while events
            .peek()
            .is_some_and(|e| e["simulation_time_s"].as_f64().unwrap() * 500. <= i as f64 + 0.5)
        {
            for p in events.next().unwrap()["placements"].as_array().unwrap() {
                let v: [f32; 3] = serde_json::from_value(p["position_m"].clone()).unwrap();
                let [w, x, y, z]: [f32; 4] =
                    serde_json::from_value(p["quaternion"].clone()).unwrap();
                let h = bodies.insert(
                    RigidBodyBuilder::dynamic()
                        .can_sleep(!awake)
                        .translation(Vector::from(v) * 1000.)
                        .rotation(
                            Rotation::new_normalize(na::Quaternion::new(w, x, y, z)).scaled_axis(),
                        ),
                );
                cols.insert_with_parent(
                    ColliderBuilder::new(shape.clone()).mass(1.),
                    h,
                    &mut bodies,
                );
                handles.push(h);
            }
        }
        if i == hold {
            assert_eq!(handles.len(), 100);
            println!(
                "drop+settle {} sim s / {:?} wall",
                hold as f32 * params.dt,
                timer.elapsed()
            );
            initial = handles.iter().map(|&h| *bodies[h].translation()).collect();
            timer = Instant::now();
        }
        if i >= hold && (i - hold) % 25 == 0 {
            for (j, &h) in handles.iter().enumerate() {
                sleeping += usize::from(bodies[h].is_sleeping());
                drift[j] = drift[j].max((bodies[h].translation() - initial[j]).norm());
            }
            for pair in narrow.contact_pairs() {
                if let Some((_, c)) = pair.find_deepest_contact() {
                    depth = depth.max(-c.dist);
                }
            }
        }
        if i == hold + 5000 {
            break;
        }
        pipeline.step(
            &vector![0., 0., -9810.],
            &params,
            &mut islands,
            &mut broad,
            &mut narrow,
            &mut bodies,
            &mut cols,
            &mut joints,
            &mut multi,
            &mut ccd,
            None,
            &(),
            &(),
        );
    }
    drift.sort_by(f32::total_cmp);
    println!("sleeping {sleeping}/20100");
    println!(
        "hold {:?} wall; p50/p90/p95/max mm {:?}; >0.1 mm {}; depth mm {}",
        timer.elapsed(),
        [49, 89, 94, 99].map(|i| drift[i]),
        drift.iter().filter(|&&d| d > 0.1).count(),
        depth
    );
}
