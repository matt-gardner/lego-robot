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
    assert_eq!(&full[..10], b"LEGOPHYS\x00\x0a");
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

#[test]
fn format10_round_trips_normal_stale_state_and_format9_restores_it_empty() {
    // normal_stale's per-pair memory (regenerated last tick / degenerate) steers the next tick, so a
    // save -> restore must carry it or the restored world is not a continuation (s1747, B's
    // restore_continuation_identity: divergence at the first step).
    let mut world = settled_pair();
    assert!(!world.cache.is_empty());
    for p in world.cache.values_mut() {
        p.nstale_last = vec![(1, 2), (3, 4)];
        p.nstale_degenerate = vec![(5, 6)];
    }
    let full = world.snapshot_bytes().unwrap();
    assert_eq!(&full[..10], b"LEGOPHYS\x00\x0a");
    let back = World::restore(&full).unwrap();
    assert!(back.cache.values().all(|p| p.nstale_last == vec![(1, 2), (3, 4)] && p.nstale_degenerate == vec![(5, 6)]));
    // A format-9 file (no nstale fields) restores them empty and steps.
    let trailer_at = full.windows(STATIC_PARTS_TRAILER.len()).position(|w| w == STATIC_PARTS_TRAILER).unwrap();
    let mut snap = b"LEGOPHYS\x00\x09".to_vec();
    snap.extend(super::super::legacy_snapshot::with_version(9, || bincode::serialize(&world).unwrap()));
    snap.extend_from_slice(&full[trailer_at..]);
    let mut old = World::restore(&snap).unwrap();
    assert!(old.cache.values().all(|p| p.nstale_last.is_empty() && p.nstale_degenerate.is_empty()));
    old.step(10).unwrap();
}

#[test]
fn snapshots_carry_whether_the_arm_presses() {
    let mut world = settled_pair();
    let plain = world.snapshot_bytes().unwrap();
    world.rest.pressing = 3;
    let pressing = world.snapshot_bytes().unwrap();
    assert!(pressing.len() > plain.len());
    assert_eq!(World::restore(&pressing).unwrap().rest.pressing, 3);
    assert_eq!(World::restore(&plain).unwrap().rest.pressing, 0);
}

#[test]
fn save_restore_is_a_bit_identical_continuation() {
    let mut world = settled_pair();
    let mut back = World::restore(&world.snapshot_bytes().unwrap()).unwrap();
    for _ in 0..50 {
        world.step(1).unwrap();
        back.step(1).unwrap();
    }
    assert!(world.poses.iter().zip(back.poses.iter()).all(|(a, b)| a == b), "restored world diverged");
}
