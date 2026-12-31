//! What the overlap queries tell of worlds at rest.
use super::*;

fn wing() -> Vec<(String, [f64; 3], [f64; 4])> {
    let all: serde_json::Value = serde_json::from_str(include_str!("../../../tests/fixtures/resting_wing.json")).unwrap();
    let numbers = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>();
    all.as_array().unwrap().iter().map(|p| (p["part"].as_str().unwrap().into(), numbers(&p["xyz"]).try_into().unwrap(), numbers(&p["wxyz"]).try_into().unwrap())).collect()
}

fn world(lower: f64) -> World {
    let parts = wing();
    let mut w = World::from_catalog_part(&parts[0].0, Some(parts[0].1), Some(parts[0].2)).unwrap();
    let [x, y, z] = parts[1].1;
    w.add_catalog_part(&parts[1].0, [x, y, z - lower], parts[1].2).unwrap();
    w
}

#[test]
fn a_plate_at_rest_on_a_wing_is_not_told_to_overlap() {
    let deepest = |w: &World| w.current_contacts().iter().filter(|c| (c.0, c.1) == (1, 2)).map(|c| -c.2 * 1e3).fold(0., f64::max);
    assert!(deepest(&world(0.)) < 0.01, "{}", deepest(&world(0.)));
    // And one that does is told by how much.
    let deep = deepest(&world(5e-4));
    assert!((deep - 0.5).abs() < 0.05, "{deep}");
}
