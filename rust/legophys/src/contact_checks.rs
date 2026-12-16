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
    // 0.6.12: the bad cold manifold (parry reported ~30.5 mm here) is now
    // rejected against the exact SAT depth; any reported depth is the true one.
    let old = deepest_contact(&table, &proxy, &pose).map(|c| c.0);
    assert!(old.map_or(true, |d| d <= bound + 1e-3), "{old:?}");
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
    let source = crate::static_manifold::generate(&table, &proxy, &pose, 0.02, &[]).unwrap();
    assert!(!source.is_empty() && source.iter().map(|m| m.points.len()).sum::<usize>() >= 3);
    for m in &source {
        let first = m.subshape_pos1.unwrap_or_default().cast::<f64>();
        let second = m.subshape_pos2.unwrap_or_default().cast::<f64>();
        let normal = first.rotation * m.local_n1.cast::<f64>();
        assert!((normal - V::z()).norm() < 1e-12);
        for p in &m.points {
            let p1 = first * p.local_p1.cast::<f64>();
            let p2 = pose * (second * p.local_p2.cast::<f64>());
            assert!((p1.z + 3.).abs() < 1e-6);
            assert!(((p2 - p1).dot(&normal) - p.dist as f64).abs() < 2e-6);
            assert!(p.dist > -0.005 && p.dist <= 0.02);
        }
    }
    let source_depth = crate::static_manifold::deepest(&table, &proxy, &pose)
        .unwrap()
        .unwrap()
        .0;
    assert!((source_depth - measured).abs() < 1e-6);
    println!("old manifold={old:?} mm; SAT={measured} mm; constructive escape={bound} mm; source={source_depth} mm");
}
