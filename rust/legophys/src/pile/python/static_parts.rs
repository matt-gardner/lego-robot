//! PURE: World.add_static_catalog_part (fixture manifest, no Python).
use super::*;

pub(super) fn fixture() -> String {
    serde_json::json!({"schema":"rust-catalog-part-v1","schema_version":1,"part_id":"static_annular_pure",
        "units":{"length":"m","mass":"kg","inertia":"kg*m^2"},
        "frame":{"up":"+Z","handedness":"right","metres_per_ldu":0.0004,
            "ldraw_to_body":[[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]},
        "inertial":{"mass_kg":0.00267,"center_of_mass_m":[0.,0.,0.],
            "principal_axes_wxyz":[1.,0.,0.,0.],
            "diagonal_kg_m2":[2e-8,2e-8,3e-8],"model":"test_explicit_not_geometry_derived"},
        "material":{"density_kg_m3":1050.,"friction":0.5,"measured":false},
        "shapes":[
            {"kind":"annular_tube","axis":"+Z","pose":{"xyz":[0.,0.,0.],"quat":[1.,0.,0.,0.]},
             "outer_radius_m":0.0024,"inner_radius_m":0.0016,"half_length_m":0.0008,"end_clip_planes":[]},
            {"kind":"cylinder","radius_m":0.001,"half_length_m":0.0008,
             "pose":{"xyz":[0.004,0.,0.],"quat":[1.,0.,0.,0.]},"end_clip_planes":[]}],
        "provenance":{"test":"static catalog part pure"}}).to_string()
}

#[test]
fn pure_static_catalog_part_is_table_leaves_with_annuli_and_snapshot_trailer() {
    let text = fixture();
    let mut world = World::from_catalog_part(&text, Some([0., 0., 0.012]), Some([1., 0., 0., 0.])).unwrap();
    let plain = world.snapshot_bytes().unwrap();
    assert!(!plain.windows(STATIC_PARTS_TRAILER.len()).any(|w| w == STATIC_PARTS_TRAILER));
    let id = world.add_static_catalog_part(&text, [0., 0., 0.01], [1., 0., 0., 0.], None).unwrap();
    assert_eq!(id, STATIC_PART_ID_BASE);
    // Table compound: plain table + the part's two leaves; ids/frictions per
    // leaf; the annulus is re-keyed to table leaf 1 (tube), none on leaf 2.
    let leaves = world.table.as_compound().unwrap().shapes().len();
    assert_eq!(leaves, 3);
    assert_eq!(world.table_leaves, vec![(STATIC_PART_ID_BASE, 0.5), (STATIC_PART_ID_BASE, 0.5)]);
    assert_eq!(world.table_annuli.get(&1).copied(), Some(1.6));
    assert!(world.table_annuli.get(&2).is_none());
    assert_eq!(world.table_leaf_id(0), 0);
    assert_eq!(world.table_leaf_id(2), STATIC_PART_ID_BASE);
    assert!(world.static_leaves.as_ref().is_some_and(|s| s.prefix.as_compound().is_none() && s.bounds.len() == 2));
    // The dynamic tube lands on the static tube's rim (bores hollow, rims
    // solid) and stays there: centre 1.6 mm above the static's.
    world.step(400).unwrap();
    let z = world.poses[1].translation.z;
    assert!((z - 11.6).abs() < 0.05, "rest z {z} mm");
    // Snapshot: the trailer restores ids/annuli; stepping on is bit-identical.
    let snap = world.snapshot_bytes().unwrap();
    let mut restored = World::restore(&snap).unwrap();
    assert_eq!(restored.table_leaves, world.table_leaves);
    assert_eq!(restored.table_annuli.get(&1).copied(), Some(1.6));
    world.step(50).unwrap();
    restored.step(50).unwrap();
    for (p, q) in world.poses.iter().zip(&restored.poses) {
        assert_eq!(p.translation.vector.map(f64::to_bits), q.translation.vector.map(f64::to_bits));
    }
    // Static part ids never collide with static boxes.
    let b = world.add_static_box([0.1, 0., 0.0075], [0.0025, 0.05, 0.0075], [1., 0., 0., 0.], None).unwrap();
    assert_eq!(b, STATIC_ID_BASE);
    assert_eq!(world.table_leaf_id(1), STATIC_ID_BASE);
    assert_eq!(world.table_leaf_id(2), STATIC_PART_ID_BASE);
    assert!(world.add_static_catalog_part(&text, [0., 0., 0.], [2., 0., 0., 0.], None).is_err());
}
