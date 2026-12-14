use super::*;
use rapier3d::{
    na::{Isometry3, Point3, Quaternion, Translation3, UnitQuaternion},
    parry::shape::SharedShape,
};

fn frame(value: &serde_json::Value) -> Isometry3<f64> {
    let xyz = &value["xyz"];
    let q = &value["quat"];
    Isometry3::from_parts(
        Translation3::new(
            xyz[0].as_f64().unwrap() * 1000.,
            xyz[1].as_f64().unwrap() * 1000.,
            xyz[2].as_f64().unwrap() * 1000.,
        ),
        UnitQuaternion::new_normalize(Quaternion::new(
            q[0].as_f64().unwrap(),
            q[1].as_f64().unwrap(),
            q[2].as_f64().unwrap(),
            q[3].as_f64().unwrap(),
        )),
    )
}

#[test]
fn exact_cold_plate_fixture_has_constructive_micrometre_escape_not_30mm_depth() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/cold_table_plate.json")).unwrap();
    let mut fixed = Vec::new();
    for geom in data["fixed"].as_array().unwrap() {
        let size: Vec<f32> = geom["size"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32 * 1000.)
            .collect();
        let mut pose = frame(&geom["pose"]);
        let shape = if geom["kind"] == "plane" {
            pose *= Isometry3::translation(0., 0., -10.);
            SharedShape::cuboid(size[0].max(1000.), size[1].max(1000.), 10.)
        } else {
            SharedShape::cuboid(size[0], size[1], size[2])
        };
        fixed.push((pose.cast(), shape));
    }
    let table = SharedShape::compound(fixed);
    let object = &data["object"];
    let geom = &object["geoms"][0];
    let points: Vec<_> = geom["vertices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            Point3::new(
                p[0].as_f64().unwrap() as f32 * 1000.,
                p[1].as_f64().unwrap() as f32 * 1000.,
                p[2].as_f64().unwrap() as f32 * 1000.,
            )
        })
        .collect();
    let child = frame(&geom["pose"]).cast::<f32>();
    let proxy = SharedShape::compound(vec![(child, SharedShape::convex_hull(&points).unwrap())]);
    let pose = frame(&object["pose"]);
    let bound = -3.
        - points
            .iter()
            .map(|p| (pose * (child.cast::<f64>() * p.cast::<f64>())).z)
            .fold(f64::INFINITY, f64::min);
    assert!(bound > 0. && bound < 0.005); // Millimetres: constructive <5um escape.
    let old = deepest_contact(&table, &proxy, &pose).unwrap().0;
    assert!(old > 30. && old < 31.); // Exact reproduction of the bad cold manifold.
    let measured = cold_static::depth(&table, &proxy, &pose).unwrap().unwrap();
    assert!((measured - bound).abs() < 1e-8);
    let escaped = Isometry3::translation(0., 0., bound + 0.0001) * pose;
    assert_eq!(cold_static::depth(&table, &proxy, &escaped).unwrap(), None);
    let deeper = Isometry3::translation(0., 0., -0.1) * pose;
    assert!(
        (cold_static::depth(&table, &proxy, &deeper)
            .unwrap()
            .unwrap()
            - (bound + 0.1))
            .abs()
            < 1e-8
    );
    println!("old manifold={old} mm; SAT={measured} mm; constructive escape={bound} mm");
}
