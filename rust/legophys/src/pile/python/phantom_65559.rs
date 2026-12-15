//! Regression: phantom cold depth for 65559 on the table at a 5e-7 rad tilt.
//! Its underside annular tubes hang above the table; `ring` correctly finds
//! no end contact, and the old side-wall `tilted_line` fallback against the
//! 800 mm table cuboid returned EPA garbage (-103..-175 mm, witnesses at
//! y = 394 mm), reported by current_contacts as 175-389 mm overlaps.
use super::*;

const MANIFEST: &str = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v8-065/seed_00123/pieces/65559.json";

#[test]
fn tilted_65559_on_table_has_no_phantom_tube_depth() {
    let Ok(text) = std::fs::read_to_string(MANIFEST) else {
        eprintln!("skip: {MANIFEST} not available");
        return;
    };
    let pose = [2.500144712991599e-06, 5.004221934667638e-07, 0.006600008577864693, 0.9999999997217683, 4.907036792612557e-07, 2.7384102403119436e-08, 2.358432589968869e-05];
    let w = World::from_catalog_part(&text, Some([pose[0], pose[1], pose[2]]), Some([pose[3], pose[4], pose[5], pose[6]])).unwrap();
    let rel = w.poses[0].inv_mul(&w.poses[1]);
    use rapier3d::parry::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    DefaultQueryDispatcher.contact_manifolds(&rel.cast(), w.table.as_ref(), w.parts[0].shape.as_ref(), 0., &mut manifolds, &mut None).unwrap();
    crate::tube::refine(&w.table, &w.parts[0].shape, w.body_annuli(0), w.body_annuli(1), &rel.cast(), 0., &mut manifolds);
    let deepest = manifolds.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(0f32, f32::min);
    assert!(deepest > -0.01, "phantom depth {deepest} mm");
    let cold = w.current_contacts();
    assert!(cold.iter().all(|c| c.2 > -1e-5), "{cold:?}");
}
