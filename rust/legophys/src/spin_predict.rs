//! S1: spin-predicted speculative witness for fast-rotating curved leaves.
//!
//! Speculative rows are body-fixed witnesses moved rigidly through the step.
//! On a curved leaf (cylinder rim, disc edge) spinning fast, the point that
//! will be deepest at the end of the step is a different body point from the
//! current witness: a 6141 spun to ~260 rad/s by a wall impact turns ~0.5 rad
//! in one 2 ms step and its rim swings 1.07 mm into the wall although every
//! current witness stayed clear (rim_corner_6141_slide_2ms). Here the pair
//! is queried once at the end-of-step pose predicted from the current
//! velocities; if that pose overlaps, the body point of B that is deepest
//! there becomes one more witness, with its CURRENT gap along the predicted
//! normal. The existing speculative machinery then moves it rigidly through
//! the step, so its bias already accounts for the curved path.
//! Only bodies whose rotation this step makes the linear (body-fixed)
//! prediction err by more than the 5 um contact slop are queried
//! (reach * theta^2 / 2 > 0.005 mm), so resting piles never pay for it.
//! Off: LEGOPHYS_NO_SPIN_PREDICT=1.
use super::{Body, V};
use rapier3d::na::{Isometry3, Point3, UnitQuaternion};
use rapier3d::parry::query::{ContactManifold, TrackedContact};
use rapier3d::parry::shape::{PackedFeatureId, SharedShape};

pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGOPHYS_NO_SPIN_PREDICT").is_none())
}

/// Curved-support row (A, s974): off with LEGOPHYS_NO_CURVED_SUPPORT=1
/// (independent of S1's LEGOPHYS_NO_SPIN_PREDICT).
/// curved_support rows are speculative and kept out of F4 projection
/// (default ON, 0.6.16). The row sits at the point the body rolls ONTO; as a
/// bias-0 touching row and an F4 projection row it held legitimate rolling
/// (stud roll-off +12% -> +27% lag vs exact; F4 alone caused it). Speculative
/// bias (gap + 5 um)/h lets it close to the rest depth. Gates: physics-pile-
/// defects-b gate-curved-spec-{slow,release}. Off: LEGOPHYS_NO_CURVED_SPEC
/// (A2's rule: unset or 0/false/off/no = keep default).
pub fn curved_spec_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var_os("LEGOPHYS_NO_CURVED_SPEC").is_some_and(|s| {
            !matches!(s.to_string_lossy().trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
        })
    })
}

pub fn curved_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGOPHYS_NO_CURVED_SUPPORT").is_none())
}

/// Curved-support row for a slowly rotating body on a curved (annular tube)
/// contact: the support point migrates along the curved surface, and the
/// current body-fixed rows cannot stop the new support sinking by the
/// second-order curvature term each step (s974: u8101 rocking on two tube
/// sides, ~0.1 um per tick lifted back by F4 = sustained rocking). The
/// deepest point at the rotation-predicted pose (S1's predict(), exact
/// annulus-aware query) becomes one bias-0 row at its current gap. Unlike
/// witness() there is no fast-rotation gate and no depth margin: this row is
/// coverage, not a correction, and is dropped when it duplicates an
/// existing row (the caller dedups) or lies beyond the prediction band.
#[allow(clippy::too_many_arguments)]
pub fn curved_support(
    first: &SharedShape,
    second: &SharedShape,
    annuli_a: &crate::collision::Annuli,
    annuli_b: &crate::collision::Annuli,
    pose_a: &Isometry3<f64>,
    pose_b: &Isometry3<f64>,
    next_a: &Isometry3<f64>,
    next_b: &Isometry3<f64>,
    band: f64,
) -> Option<ContactManifold<(), V>> {
    let rel = next_a.inv_mul(next_b);
    let (depth, n_local, p1_local) = crate::deepest_contact_with_annuli(first, second, annuli_a, annuli_b, &rel)?;
    if !depth.is_finite() || depth < -band {
        return None;
    }
    let m = row_from_deepest(depth, &n_local, &p1_local, pose_a, pose_b, next_a, next_b)?;
    (f64::from(m.points[0].dist) <= band).then_some(m)
}

/// Sub-shape id marking an S1 witness manifold (reported as unresolved).
pub const MARK: u32 = u32::MAX;

/// Curved-support anchoring (A2, s974): one row per touching curved LEAF
/// pair (its own deepest point at the predicted pose, carrying the leaf ids)
/// instead of one row at the whole pair's deepest point, which alternated
/// between u8101's two rims tick to tick, and a warm start carried from last
/// tick's row on the same leaves. Off (one unresolved, cold row per pair):
/// LEGOPHYS_NO_CURVED_ANCHOR=1.
pub fn curved_anchor_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGOPHYS_NO_CURVED_ANCHOR").is_none())
}

/// Feature id marking an anchored curved-support row (pile.rs stores its
/// impulse for the next tick before dropping it).
pub const CURVED_FID: u32 = (1 << 30) - 2;

/// `curved_support` per leaf pair in `leaves` (subshape ids of the pair's
/// touching curved manifolds): rows carry the leaf ids and CURVED_FID.
#[allow(clippy::too_many_arguments)]
pub fn curved_support_leaves(
    first: &SharedShape,
    second: &SharedShape,
    annuli_a: &crate::collision::Annuli,
    annuli_b: &crate::collision::Annuli,
    pose_a: &Isometry3<f64>,
    pose_b: &Isometry3<f64>,
    next_a: &Isometry3<f64>,
    next_b: &Isometry3<f64>,
    band: f64,
    leaves: &[(u32, u32)],
) -> Vec<ContactManifold<(), V>> {
    let rel = next_a.inv_mul(next_b);
    let mut out = Vec::new();
    for (s1, s2, depth, n_local, p1_local) in crate::deepest_contacts_per_leaf(first, second, annuli_a, annuli_b, &rel) {
        if !leaves.contains(&(s1, s2)) || !depth.is_finite() || depth < -band {
            continue;
        }
        let Some(mut m) = row_from_deepest(depth, &n_local, &p1_local, pose_a, pose_b, next_a, next_b) else { continue };
        if f64::from(m.points[0].dist) > band {
            continue;
        }
        m.subshape1 = s1;
        m.subshape2 = s2;
        m.points[0].fid1 = PackedFeatureId::vertex(CURVED_FID);
        out.push(m);
    }
    out
}

/// Upper bound on how far the deepest point of body `b` can move off its
/// current body-fixed witnesses this step (mm): reach * |w| dt. Witness sets
/// are sparse on curved leaves (a few rim points), so the true support can
/// swing by the full arc, not just the chord's theta^2 sagitta.
pub fn spin_error(body: &Body, reach: f64, dt: f64) -> f64 {
    // Fast rotation only (> 0.05 rad per step, 25 rad/s at 2 ms): slow
    // settling rocks are carried by the existing witnesses.
    if body.spin.norm() * dt <= 0.05 {
        return 0.;
    }
    reach * body.spin.norm() * dt
}

/// Pose after one step's ROTATION at the current spin, about the COM. The
/// translation is left out on purpose: it moves every body point alike, so
/// the existing rows already carry it exactly (including this step's gravity,
/// which would otherwise show up as a spurious 0.04 mm "overlap" for every
/// body resting on a support).
pub fn predict(pose: &Isometry3<f64>, center: &Point3<f64>, body: &Body, dt: f64) -> Isometry3<f64> {
    let com = pose * center;
    let rotation = UnitQuaternion::from_scaled_axis(body.spin * dt) * pose.rotation;
    Isometry3::from_parts((com.coords - rotation * center.coords).into(), rotation)
}

/// The spin-predicted witness manifold for pair (a, b), or None.
#[allow(clippy::too_many_arguments)]
pub fn witness(
    first: &SharedShape,
    second: &SharedShape,
    annuli_a: &crate::collision::Annuli,
    annuli_b: &crate::collision::Annuli,
    pose_a: &Isometry3<f64>,
    pose_b: &Isometry3<f64>,
    next_a: &Isometry3<f64>,
    next_b: &Isometry3<f64>,
    min_depth: f64,
) -> Option<ContactManifold<(), V>> {
    let rel = next_a.inv_mul(next_b);
    let (depth, n_local, p1_local) = crate::deepest_contact_with_annuli(first, second, annuli_a, annuli_b, &rel)?;
    // Same query at the current pose: only the overlap the rotation ADDS
    // counts (row depths and this query differ on clipped/annular leaves).
    let now = crate::deepest_contact_with_annuli(first, second, annuli_a, annuli_b, &pose_a.inv_mul(pose_b)).map_or(0., |c| c.0);
    let min_depth = min_depth.max(now + 0.02);
    if std::env::var_os("LEGOPHYS_DIAG_SPIN").is_some() {
        eprintln!("S1 depth {depth:.4} min {min_depth:.4} n {:?}", n_local.as_slice());
    }
    if !(depth > min_depth && depth.is_finite()) {
        return None;
    }
    row_from_deepest(depth, &n_local, &p1_local, pose_a, pose_b, next_a, next_b)
}

/// Shared predicted-support helper (S1 and the curved-support row): the
/// deepest contact `(depth, n_local, p1_local)` found at the predicted pose
/// (A frame) becomes a witness manifold holding B's deepest body point with
/// its CURRENT gap along the predicted normal.
pub fn row_from_deepest(
    depth: f64,
    n_local: &rapier3d::na::Vector3<f64>,
    p1_local: &Point3<f64>,
    pose_a: &Isometry3<f64>,
    pose_b: &Isometry3<f64>,
    next_a: &Isometry3<f64>,
    next_b: &Isometry3<f64>,
) -> Option<ContactManifold<(), V>> {
    let (n_local, p1_local) = (*n_local, *p1_local);
    // B's deepest point at the predicted pose, as a B body point.
    let p2_next = next_a * (p1_local - n_local * depth);
    let q_b = next_b.inverse_transform_point(&p2_next);
    // Its current position and gap along the predicted normal (A frame
    // normal carried by A's current rotation).
    let n_now = pose_a.rotation * n_local;
    let p_b_now = pose_b * q_b;
    let p_a_plane = pose_a * p1_local;
    let gap = n_now.dot(&(p_b_now - p_a_plane));
    if !gap.is_finite() {
        return None;
    }
    let mut m = ContactManifold::with_data(MARK, MARK, ());
    m.local_n1 = n_local.cast();
    m.local_n2 = (pose_b.rotation.inverse() * -n_now).cast();
    let p1 = pose_a.inverse_transform_point(&(p_b_now - n_now * gap));
    m.points.push(TrackedContact::new(
        p1.cast(),
        q_b.cast(),
        PackedFeatureId::UNKNOWN,
        PackedFeatureId::UNKNOWN,
        gap as f32,
    ));
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::Vector3;

    /// The shared helper reproduces witness() exactly on the S1 unit case.
    #[test]
    fn s1_row_from_deepest_reproduces_witness() {
        let wall = SharedShape::cuboid(5., 50., 50.);
        let disc = SharedShape::cylinder(0.6, 4.);
        let none = crate::collision::Annuli::new();
        let pose_a = Isometry3::translation(0., 0., 0.);
        let pose_b = Isometry3::from_parts(
            Vector3::new(5.9, 0., 0.).into(),
            UnitQuaternion::from_scaled_axis(Vector3::z() * std::f64::consts::FRAC_PI_2),
        );
        let body = Body { velocity: V::zeros(), spin: V::new(0., 0., 260.), inverse_mass: 1., inverse_inertia: super::super::M::identity() };
        let next_b = predict(&pose_b, &Point3::origin(), &body, 0.002);
        let w = witness(&wall, &disc, &none, &none, &pose_a, &pose_b, &pose_a, &next_b, 0.02).unwrap();
        let (d, n, p1) = crate::deepest_contact_with_annuli(&wall, &disc, &none, &none, &pose_a.inv_mul(&next_b)).unwrap();
        let h = row_from_deepest(d, &n, &p1, &pose_a, &pose_b, &pose_a, &next_b).unwrap();
        assert_eq!(w.local_n1, h.local_n1);
        assert_eq!(w.local_n2, h.local_n2);
        assert_eq!(w.points[0].local_p1, h.points[0].local_p1);
        assert_eq!(w.points[0].local_p2, h.points[0].local_p2);
        assert_eq!(w.points[0].dist, h.points[0].dist);
        // curved_support (no gate, no margin) returns the same row here.
        let c = curved_support(&wall, &disc, &none, &none, &pose_a, &pose_b, &pose_a, &next_b, 10.).unwrap();
        assert_eq!(c.points[0].local_p2, h.points[0].local_p2);
    }

    /// A disc (cylinder r 4, half-height 0.6) tumbling at 260 rad/s next to a
    /// wall: every current witness is clear but its rim reaches 1+ mm into
    /// the wall by the end of the step. The predicted witness exists, is a
    /// body point of the disc, and its current gap is positive (speculative).
    #[test]
    fn s1_spin_predicted_witness_finds_rim_swinging_into_wall() {
        let wall = SharedShape::cuboid(5., 50., 50.);
        let disc = SharedShape::cylinder(0.6, 4.);
        let none = crate::collision::Annuli::new();
        let pose_a = Isometry3::translation(0., 0., 0.);
        // Disc axis along x (lying against the wall face x = 5), centre at
        // 5 + 0.6 + 0.3 mm clear, tumbling about z.
        let pose_b = Isometry3::from_parts(
            Vector3::new(5.9, 0., 0.).into(),
            UnitQuaternion::from_scaled_axis(Vector3::z() * std::f64::consts::FRAC_PI_2),
        );
        let body = Body { velocity: V::zeros(), spin: V::new(0., 0., 260.), inverse_mass: 1., inverse_inertia: super::super::M::identity() };
        assert!(crate::deepest_contact_with_annuli(&wall, &disc, &none, &none, &pose_a.inv_mul(&pose_b)).is_none_or(|c| c.0 <= 0.005));
        let next_b = predict(&pose_b, &Point3::origin(), &body, 0.002);
        let m = witness(&wall, &disc, &none, &none, &pose_a, &pose_b, &pose_a, &next_b, 0.02).expect("rim swings into the wall");
        let p = &m.points[0];
        assert!(p.dist > 0., "current gap must be positive, got {}", p.dist);
        assert!(spin_error(&body, 4., 0.002) > 0.02);
        let resting = Body { spin: V::new(0., 0., 1.), ..body };
        assert!(spin_error(&resting, 4., 0.002) < 0.02);
    }
}
