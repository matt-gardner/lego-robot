//! World.attach_arm on a restored catalog pile (same native): the pile keeps its exact state and warm contact cache,
//! and with the arm parked away from it the pile evolves bitwise as the restored pile alone (arm worlds run the
//! production pile path, arm-pile-unify).
use super::*;

fn fixture() -> (String, serde_json::Value, String) {
    pyo3::prepare_freethreaded_python();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fasttests/fixtures/stack_place_3003_press.json");
    let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let desc: serde_json::Value = serde_json::from_str(fx["compiled"]["description"].as_str().unwrap()).unwrap();
    (fx["compiled"]["xml"].as_str().unwrap().to_owned(), desc, fx["parts"][0]["manifest"].to_string())
}

/// A small settled catalog pile around the origin: a 3-high 3003 stack and two loose 3003s, 0.6 s settled.
fn pile_snapshot(brick: &str) -> Vec<u8> {
    let z0 = -0.003 + 0.0096;      // origin height of a 3003 resting on the table (fixture: 6.61 mm)
    let mut w = World::from_catalog_part(brick, Some([0.0, 0.0, z0]), Some([1., 0., 0., 0.])).unwrap();
    w.add_catalog_part(brick, [0.0, 0.0, z0 + 0.0096], [1., 0., 0., 0.]).unwrap();
    w.add_catalog_part(brick, [0.0, 0.0, z0 + 0.0192], [1., 0., 0., 0.]).unwrap();
    w.add_catalog_part(brick, [0.03, 0.01, z0], [0.9238795, 0., 0., 0.3826834]).unwrap();
    w.add_catalog_part(brick, [-0.02, 0.025, z0], [1., 0., 0., 0.]).unwrap();
    w.step(300).unwrap();
    w.snapshot_bytes().unwrap()
}

fn arm_only(desc: &serde_json::Value, base_x: f64) -> String {
    let mut d = desc.clone();
    d["base"]["xyz"] = serde_json::json!([base_x, 0.0, 0.0]);
    assert!(d["objects"].as_array().unwrap().is_empty());
    d.to_string()
}

fn cache_bits(w: &World) -> Vec<((usize, usize), Vec<[u64; 3]>)> {
    w.cache
        .iter()
        .map(|(k, p)| (*k, p.manifolds.iter().flat_map(|m| m.points.iter().map(|q| q.data.map(f64::to_bits).into())).collect()))
        .collect()
}

#[test]
fn attached_arm_parked_away_leaves_the_restored_pile_bitwise_unchanged() {
    let (xml, desc, brick) = fixture();
    let snap = pile_snapshot(&brick);
    let mut alone = World::restore(&snap).unwrap();
    let mut armed = World::restore(&snap).unwrap();
    armed.attach_arm(&xml, &arm_only(&desc, -0.35)).unwrap();
    // (b) the warm contact cache survives the attach, and it is genuinely warm (loaded rows)
    let warm = cache_bits(&alone);
    assert!(warm.iter().any(|(_, v)| v.iter().any(|d| d.iter().any(|&b| f64::from_bits(b) != 0.))), "pile cache not warm");
    assert_eq!(cache_bits(&armed), warm, "attach_arm changed the warm contact cache");
    assert_eq!(armed.dt, alone.dt, "attach_arm keeps the world's dt");
    assert_eq!(armed.poses.len(), alone.poses.len(), "attach_arm adds no bodies");
    let goal = armed.joints().unwrap();
    armed.control(goal).unwrap();
    // (a) bitwise pile parity with the arm parked 0.35 m away (no arm contact)
    for block in 0..8 {
        alone.step(50).unwrap();
        armed.step(50).unwrap();
        assert!(armed.current_arm_contacts().is_empty(), "the parked arm touches something (block {block})");
        for (i, (p, q)) in alone.poses.iter().zip(&armed.poses).enumerate() {
            assert_eq!(p.translation.vector.map(f64::to_bits), q.translation.vector.map(f64::to_bits), "body {i} position, block {block}");
            assert_eq!(p.rotation.coords.map(f64::to_bits), q.rotation.coords.map(f64::to_bits), "body {i} rotation, block {block}");
        }
        for (i, (a, b)) in alone.bodies.iter().zip(&armed.bodies).enumerate() {
            assert_eq!(a.velocity.map(f64::to_bits), b.velocity.map(f64::to_bits), "body {i} velocity, block {block}");
            assert_eq!(a.spin.map(f64::to_bits), b.spin.map(f64::to_bits), "body {i} spin, block {block}");
        }
    }
    assert_eq!(cache_bits(&armed), cache_bits(&alone), "warm cache diverged while stepping");
}

#[test]
fn attach_arm_rejects_a_second_arm_and_bodies_in_the_description() {
    let (xml, desc, brick) = fixture();
    let mut w = World::restore(&pile_snapshot(&brick)).unwrap();
    let mut with_objects = desc.clone();
    with_objects["objects"] = serde_json::json!([{"mass": 1.0}]);
    assert!(w.attach_arm(&xml, &with_objects.to_string()).is_err(), "objects must be rejected");
    assert!(w.robot.is_none(), "a rejected attach leaves the world arm-free");
    w.attach_arm(&xml, &arm_only(&desc, -0.35)).unwrap();
    assert!(w.attach_arm(&xml, &arm_only(&desc, -0.35)).is_err(), "second arm must be rejected");
    // a snapshot of the armed world restores with its arm (format 7)
    let s = w.snapshot_bytes().unwrap();
    let r = World::restore(&s).unwrap();
    assert!(r.robot.is_some());
}
