//! PURE: pre-format-8 snapshots (no Pair::curved_warm) restore and step.
use super::*;

/// Frame `world` in the format-6/7 layout exactly as those builds wrote it.
fn legacy_bytes(world: &World, tag: u8) -> Vec<u8> {
    let mut framed = b"LEGOPHYS\x00".to_vec();
    framed.push(tag);
    framed.extend(super::super::legacy_snapshot::with_version(7, || bincode::serialize(world).unwrap()));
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
fn format6_snapshot_restores_and_steps() {
    let mut world = settled_pair();
    // Statics ride in trailers after the body; append them as format 6 did.
    let mut snap = legacy_bytes(&world, 6);
    let full = world.snapshot_bytes().unwrap();
    assert_eq!(&full[..10], b"LEGOPHYS\x00\x0a");
    let trailer_at = full.windows(STATIC_PARTS_TRAILER.len()).position(|w| w == STATIC_PARTS_TRAILER).unwrap();
    snap.extend_from_slice(&full[trailer_at..]);
    let mut restored = World::restore(&snap).unwrap();
    assert_eq!(restored.poses.len(), world.poses.len());
    restored.step(100).unwrap();
    world.step(100).unwrap();
    assert!(restored.poses == world.poses, "the layout must not change what is remembered");
    assert!(World::restore(&full).is_ok());
}

/// Worlds of versions 0.6 carry their solver's contacts in the middle of everything else.
#[test]
fn old_contacts_are_read_past_in_every_format() {
    let shapes = [(SharedShape::cuboid(5., 5., 5.), Isometry3::translation(0f32, 0., 9.99))];
    let mut pair = OldPair { curved_warm: vec![(1, 2, Point3::origin(), V::x())], nstale_last: vec![(1, 2), (3, 4)], nstale_degenerate: vec![(5, 6)], ..OldPair::default() };
    for (shape, at) in &shapes {
        crate::guarded::manifolds(&crate::hull_support::Dispatcher, at, shape.as_ref(), shape.as_ref(), 0.1, &mut pair.manifolds, &mut pair.workspace);
    }
    assert!(!pair.manifolds.is_empty());
    let old = BTreeMap::from([((0usize, 1usize), pair.clone()), ((1, 2), pair)]);
    for version in [7, 8, 9, 10] {
        let bytes = super::super::legacy_snapshot::with_version(version, || bincode::serialize(&(&old, 77u64)).unwrap());
        let (_, after): (OldContacts, u64) = super::super::legacy_snapshot::with_version(version, || bincode::deserialize(&bytes).unwrap());
        assert_eq!(after, 77, "format {version}");
    }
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
fn what_the_solver_of_0_6_remembered_is_skipped() {
    let mut world = settled_pair();
    let full = world.snapshot_bytes().unwrap();
    let at = full.windows(REALTIME_TRAILER.len()).position(|w| w == REALTIME_TRAILER).unwrap();
    let old = [OLD_TRAILERS[0], &[7; 40], OLD_TRAILERS[1], &[3]].concat();
    // Before the memory of this solver, as 0.7.0rc2 wrote it, and without that, as 0.6 did.
    let mut both = World::restore(&[&full[..at], &old, &full[at..]].concat()).unwrap();
    assert!(World::restore(&[&full[..at], &old].concat()).unwrap().step(10).is_ok());
    both.step(50).unwrap();
    world.step(50).unwrap();
    assert!(world.poses == both.poses, "the memory of this solver must not be lost");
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
