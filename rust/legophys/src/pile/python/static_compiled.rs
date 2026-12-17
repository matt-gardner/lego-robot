//! Static boxes on a COMPILED arm world (from_compiled): the compiled `fixed` compound (plane + parking box) must
//! stay the table's base leaves when statics are appended, before or after catalog parts, and across snapshots.
use super::*;

fn compiled() -> World {
    pyo3::prepare_freethreaded_python();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fasttests/fixtures/stack_place_3003_press.json");
    let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    scene::load(fx["compiled"]["xml"].as_str().unwrap(), fx["compiled"]["description"].as_str().unwrap()).unwrap()
}

fn brick() -> String {
    serde_json::json!({"schema":"rust-catalog-part-v1","schema_version":1,"part_id":"static_compiled_box",
        "units":{"length":"m","mass":"kg","inertia":"kg*m^2"},
        "frame":{"up":"+Z","handedness":"right","metres_per_ldu":0.0004,"ldraw_to_body":[[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]},
        "inertial":{"mass_kg":0.002,"center_of_mass_m":[0.,0.,0.],"principal_axes_wxyz":[1.,0.,0.,0.],
            "diagonal_kg_m2":[2e-8,2e-8,2e-8],"model":"test_explicit_not_geometry_derived"},
        "material":{"density_kg_m3":1050.,"friction":0.5,"measured":false},
        "shapes":[{"kind":"box","pose":{"xyz":[0.,0.,0.],"quat":[1.,0.,0.,0.]},"half_extents_m":[0.004,0.004,0.002]}],
        "provenance":{"test":"static box on compiled world"}}).to_string()
}

fn leaf_signature(table: &SharedShape) -> Vec<(rapier3d::parry::shape::ShapeType, [f32; 3])> {
    table.as_compound().unwrap().shapes().iter().map(|(p, s)| (s.shape_type(), p.translation.vector.into())).collect()
}

#[test]
fn static_box_on_compiled_world_keeps_the_compiled_fixed_leaves() {
    let mut w = compiled();
    // The compiled base: plane + parking box (2 leaves), no statics yet.
    let base = leaf_signature(&w.table);
    assert_eq!(base.len(), 2, "compiled fixed compound");
    assert!(w.parts.is_empty() && w.robot.is_some());
    // Allowed on a compiled arm world before any catalog part (was: "requires a catalog world").
    let rim = w.add_static_box([0.3, -0.25, 0.007], [0.005, 0.05, 0.01], [1., 0., 0., 0.], Some(0.8)).unwrap();
    assert_eq!(rim, STATIC_ID_BASE);
    let sig = leaf_signature(&w.table);
    assert_eq!(sig.len(), 3);
    assert_eq!(&sig[..2], &base[..], "compiled plane + parking box are still leaves 0..2 (not the benchmark cuboid)");
    assert_eq!((w.table_leaf_id(0), w.table_leaf_id(1), w.table_leaf_id(2)), (0, 0, STATIC_ID_BASE));
    assert_eq!(w.static_frictions(), vec![TABLE_FRICTION, 0.8], "pair_friction indexes leaf - 1");
    // A second box after a catalog part was appended: base still intact, ids in order.
    let text = brick();
    // b1 rests on the compiled plane at x = 0.5 m: outside the 0.4 m benchmark cuboid, inside the compiled plane.
    w.add_catalog_part(&text, [0.5, 0.3, 0.0005], [1., 0., 0., 0.]).unwrap();
    // b2 lands on top of the rim box (top at z = 0.017 m).
    w.add_catalog_part(&text, [0.3, -0.25, 0.0195], [1., 0., 0., 0.]).unwrap();
    let second = w.add_static_box([0.3, 0.25, 0.007], [0.005, 0.05, 0.01], [1., 0., 0., 0.], None).unwrap();
    assert_eq!(second, STATIC_ID_BASE + 1);
    let sig = leaf_signature(&w.table);
    assert_eq!(sig.len(), 4);
    assert_eq!(&sig[..2], &base[..]);
    assert_eq!(w.table_leaf_id(3), STATIC_ID_BASE + 1);
    let goal = w.joints().unwrap();
    w.control(goal).unwrap();
    w.step(800).unwrap();
    let z1 = w.poses[1].translation.z;
    let z2 = w.poses[2].translation.z;
    assert!((z1 - (-3.0 + 2.0)).abs() < 0.05, "b1 rests on the compiled plane beyond the benchmark cuboid: z {z1} mm");
    assert!((z2 - (17.0 + 2.0)).abs() < 0.05, "b2 rests on the rim box: z {z2} mm");
    // Snapshot round trip: the base is re-derived, a further add keeps it.
    let snap = w.snapshot_bytes().unwrap();
    let mut r = World::restore(&snap).unwrap();
    assert_eq!(r.table_leaves, w.table_leaves);
    assert_eq!(r.static_frictions(), w.static_frictions());
    let third = r.add_static_box([0.25, 0., 0.007], [0.005, 0.005, 0.01], [1., 0., 0., 0.], None).unwrap();
    assert_eq!(third, STATIC_ID_BASE + 2);
    let sig = leaf_signature(&r.table);
    assert_eq!(sig.len(), 5);
    assert_eq!(&sig[..2], &base[..], "restored world keeps the compiled base leaves on a further add");
}

#[test]
fn static_box_on_catalog_world_is_unchanged() {
    // Catalog worlds: leaf 0 is still the benchmark cuboid at identity, statics from leaf 1, ids/frictions as before.
    pyo3::prepare_freethreaded_python();
    let mut w = World::from_catalog_part(&brick(), Some([0., 0., 0.002]), Some([1., 0., 0., 0.])).unwrap();
    let plain = w.table.clone();
    assert!(plain.as_compound().is_none());
    w.add_static_box([0.1, 0., 0.0075], [0.0025, 0.05, 0.0075], [1., 0., 0., 0.], Some(0.7)).unwrap();
    let leaves = w.table.as_compound().unwrap().shapes();
    assert_eq!(leaves.len(), 2);
    assert_eq!(leaves[0].0, Isometry3::identity());
    assert_eq!(leaves[0].1.as_cuboid().unwrap().half_extents, plain.as_cuboid().unwrap().half_extents);
    assert_eq!((w.table_leaf_id(0), w.table_leaf_id(1)), (0, STATIC_ID_BASE));
    assert_eq!(w.static_frictions(), vec![0.7]);
    // Restore re-derives the base as the plain cuboid.
    let r = World::restore(&w.snapshot_bytes().unwrap()).unwrap();
    assert!(r.base_table.as_ref().is_some_and(|b| b.as_cuboid().is_some()));
}
