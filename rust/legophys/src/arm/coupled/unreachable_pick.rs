//! start_pick on an unreachable target must not panic (fasttests
//! arm_pick_primitive_after100: "unreachable z 219.2" from Coupled::ik).
use super::*;

const SO101: &str = "/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml";

fn poses(z: f64) -> Vec<Pose> {
    // Table + 100 upright bricks on a grid, all at height `z` (mm).
    let mut p = vec![Pose::translation(0., 0., -10.)];
    for i in 0..100 {
        p.push(Pose::translation((i % 10) as f64 * 40. - 180., (i / 10) as f64 * 40. - 180., z));
    }
    p
}

#[test]
fn ik_reports_unreachable_height_instead_of_panicking() {
    let model = Arm::load(&std::fs::read_to_string(SO101).unwrap());
    let mut q = Q::new(0., 0.4, 0., HALF_PI - 0.4, 0., 0.04);
    assert!(Robot::ik(&model, &mut q, 5000.).is_err());
    let mut q = Q::new(0., 0.4, 0., HALF_PI - 0.4, 0., 0.04);
    assert!(Robot::ik(&model, &mut q, 6.6 + GRIP_HEIGHT + 65.).is_ok());
}

#[test]
fn accessible_pick_with_only_unreachable_targets_is_an_error_not_a_panic() {
    let brick = SharedShape::cuboid(16., 8., 5.7);
    // A panic here fails the test.
    let r = Robot::load(Path::new(SO101), &poses(5000.), &brick, false, true, true).map(|r| r.target);
    assert!(r.is_err(), "no reachable target must be reported: {:?}", r);
}

#[test]
fn accessible_pick_skips_an_unreachable_default_target() {
    // Default seed target 85 is lifted out of reach; the search must pick a
    // reachable upright brick instead of panicking in the seed IK.
    let brick = SharedShape::cuboid(16., 8., 5.7);
    let mut p = poses(6.6);
    p[85].translation.vector.z = 5000.;
    let target = Robot::load(Path::new(SO101), &p, &brick, false, true, true).expect("reachable target exists");
    assert_ne!(target.target, 85);
}
