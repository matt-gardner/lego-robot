//! PURE: pre-format-8 snapshots (no Pair::curved_warm) restore and step.
use super::*;

/// Frame `world` in the format-6/7 layout exactly as those builds wrote it.
fn legacy_bytes(world: &World, tag: u8) -> Vec<u8> {
    let mut framed = b"LEGOPHYS\x00".to_vec();
    framed.push(tag);
    framed.extend(super::super::legacy_snapshot::with(|| bincode::serialize(world).unwrap()));
    framed
}

fn settled_pair() -> World {
    let text = super::static_parts::fixture();
    let mut world = World::from_catalog_part(&text, Some([0., 0., 0.012]), Some([1., 0., 0., 0.])).unwrap();
    world.add_static_catalog_part(&text, [0., 0., 0.01], [1., 0., 0., 0.], None).unwrap();
    world.step(200).unwrap();
    world
}

#[test]
fn format6_snapshot_restores_with_empty_curved_warm_and_steps() {
    let mut world = settled_pair();
    // Statics ride in trailers after the body; append them as format 6 did.
    let mut snap = legacy_bytes(&world, 6);
    let full = world.snapshot_bytes().unwrap();
    assert_eq!(&full[..10], b"LEGOPHYS\x00\x09");
    let trailer_at = full.windows(STATIC_PARTS_TRAILER.len()).position(|w| w == STATIC_PARTS_TRAILER).unwrap();
    snap.extend_from_slice(&full[trailer_at..]);
    let mut restored = World::restore(&snap).unwrap();
    assert!(restored.cache.values().all(|p| p.curved_warm.is_empty()));
    assert_eq!(restored.poses.len(), world.poses.len());
    restored.step(100).unwrap();
    world.step(100).unwrap();
    // Only the curved-anchor warm start differs: same rest to well under slop.
    let dz = (restored.poses[1].translation.z - world.poses[1].translation.z).abs();
    assert!(dz < 0.005, "rest diverged {dz} mm");
    // A format-8 file is not misread as legacy, and vice versa.
    assert!(World::restore(&full).is_ok());
    let mut bad = snap.clone();
    bad[9] = 8;
    assert!(World::restore(&bad).is_err());
}

#[test]
fn format7_arm_free_snapshot_restores() {
    let world = settled_pair();
    let full = world.snapshot_bytes().unwrap();
    let trailer_at = full.windows(STATIC_PARTS_TRAILER.len()).position(|w| w == STATIC_PARTS_TRAILER).unwrap();
    let mut snap = legacy_bytes(&world, 7);
    snap.extend_from_slice(&full[trailer_at..]);
    let mut restored = World::restore(&snap).unwrap();
    restored.step(10).unwrap();
}

#[test]
fn format8_snapshot_restores_without_stud_fillets_and_format9_round_trips_them() {
    let mut world = settled_pair();
    let full = world.snapshot_bytes().unwrap();
    let trailer_at = full.windows(STATIC_PARTS_TRAILER.len()).position(|w| w == STATIC_PARTS_TRAILER).unwrap();
    let mut snap = b"LEGOPHYS\x00\x08".to_vec();
    snap.extend(super::super::legacy_snapshot::with_version(8, || bincode::serialize(&world).unwrap()));
    snap.extend_from_slice(&full[trailer_at..]);
    let mut restored = World::restore(&snap).unwrap();
    restored.step(10).unwrap();
    // Format 9 carries a tagged stud's fillet through save/restore.
    let mut v: serde_json::Value = serde_json::from_str(&super::static_parts::fixture()).unwrap();
    v["shapes"][1]["role"] = serde_json::json!("stud");
    let tagged = World::from_catalog_part(&v.to_string(), Some([0., 0., 0.012]), Some([1., 0., 0., 0.])).unwrap();
    assert_eq!(tagged.parts[0].annuli.stud_fillets().get(&1).copied(), Some(super::catalog::STUD_TOP_FILLET_MM));
    let back = World::restore(&tagged.snapshot_bytes().unwrap()).unwrap();
    assert_eq!(back.parts[0].annuli.stud_fillets(), tagged.parts[0].annuli.stud_fillets());
    world.step(1).unwrap();
}
