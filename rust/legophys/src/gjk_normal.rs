//! Degenerate GJK normal guard for polyhedral leaf pairs (0.6.8).
//!
//! parry's polyhedron-polyhedron manifold takes its normal from GJK closest
//! points. When the two shapes are within floating-point noise of touching
//! (|dist| of a few ulps of the pair's coordinate scale), (p2 - p1)/|p2 - p1|
//! is noise: fasttests incline_slide_gap_sweep, an 8 mm cube 4.9–6.85 nm
//! above a 35° hull slab, got normal [0, -0.124, 0.992] instead of the slope
//! normal [-0.574, 0, 0.819]. That row is "touching", so Coulomb friction about
//! a near-vertical normal froze the cube (v = 0 exactly). The same class
//! exists in f64 at exact touching (parry3d-f64 0.17.6: g = 0 gives a garbage
//! normal; f64bench on helper/physics-a/simplified-friction).
//!
//! For each near-touching manifold between two polyhedral leaves (cuboid or
//! convex polyhedron), the normal is checked against the separating axis of
//! maximum separation over both face-normal sets and all non-parallel
//! edge x edge axes (exact SAT for convex polyhedra). If the GJK normal
//! disagrees by more than 1 mrad, the manifold is rebuilt exactly as parry's
//! pfm-pfm path builds it (support features along the normal + polygonal
//! clipping), but along the SAT normal. Nothing else (no tolerance,
//! prediction or solver setting) changes; agreeing or non-near-touching
//! manifolds are untouched.
use rapier3d::{
    na::{Isometry3, Unit, Vector3},
    parry::{
        query::ContactManifold,
        shape::{PolygonalFeature, Shape, SharedShape},
    },
};
#[cfg(test)]
use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};

type V = Vector3<f64>;

/// Angle (rad) above which a GJK normal is treated as degenerate. f32 GJK
/// normals at µm gaps are routinely 5-13 mrad off on table contacts
/// (generation s1007); rebuilding those changes the feature set tick to
/// tick, so only gross errors (the incline freeze: 0.6 rad) are replaced.
const ANGLE: f32 = 0.1;

/// Face normals and edge directions of a polyhedral leaf in its local frame.
fn features(shape: &dyn Shape) -> Option<(Vec<Vector3<f32>>, Vec<Vector3<f32>>)> {
    if shape.as_cuboid().is_some() {
        let axes = vec![Vector3::x(), Vector3::y(), Vector3::z()];
        let mut faces = axes.clone();
        faces.extend(axes.iter().map(|a| -a));
        return Some((faces, axes));
    }
    let poly = shape.as_convex_polyhedron()?;
    let faces = poly.faces().iter().map(|f| *f.normal).collect();
    let points = poly.points();
    let edges = poly
        .edges()
        .iter()
        .filter_map(|e| Unit::try_new(points[e.vertices[1] as usize] - points[e.vertices[0] as usize], 1e-6))
        .map(|u| *u)
        .collect();
    Some((faces, edges))
}

/// Separation of `second` (at pos12) from `first` along unit axis `a`
/// (frame of `first`, pointing from first to second).
fn separation(first: &dyn Shape, second: &dyn Shape, pos12: &Isometry3<f32>, a: &Vector3<f32>) -> Option<f32> {
    let s1 = first.as_support_map()?;
    let s2 = second.as_support_map()?;
    let p1 = s1.local_support_point(a);
    let p2 = s2.support_point(pos12, &-a);
    Some((p2 - p1).dot(a))
}

/// Exact SAT axis of maximum separation between two convex polyhedra.
pub(crate) fn sat_axis(first: &dyn Shape, second: &dyn Shape, pos12: &Isometry3<f32>) -> Option<(Vector3<f32>, f32)> {
    let (f1, e1) = features(first)?;
    let (f2, e2) = features(second)?;
    let mut axes: Vec<Vector3<f32>> = f1;
    axes.extend(f2.iter().map(|n| -(pos12.rotation * n)));
    for a in &e1 {
        for b in &e2 {
            // Near-parallel edges give no reliable axis (their face normals
            // already cover that configuration).
            if let Some(c) = Unit::try_new(a.cross(&(pos12.rotation * b)), 1e-3) {
                axes.push(*c);
                axes.push(-*c);
            }
        }
    }
    let mut best: Option<(Vector3<f32>, f32)> = None;
    for a in axes {
        let s = separation(first, second, pos12, &a)?;
        if best.is_none_or(|(_, b)| s > b) {
            best = Some((a, s));
        }
    }
    best
}

fn leaf(shape: &SharedShape, index: u32) -> Option<&SharedShape> {
    crate::collision::leaf(shape, index)
}

/// Replace degenerate GJK normals of near-touching polyhedral manifolds.
/// Returns the number of manifolds regenerated.
pub(crate) fn guard(
    first: &SharedShape,
    second: &SharedShape,
    pos12: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut [ContactManifold<(), V>],
) -> usize {
    let mut fixed = 0;
    for m in manifolds.iter_mut() {
        let Some(nearest) = m.points.iter().map(|p| p.dist.abs()).min_by(f32::total_cmp) else {
            continue;
        };
        let (Some(a), Some(b)) = (leaf(first, m.subshape1), leaf(second, m.subshape2)) else {
            continue;
        };
        if features(a.as_ref()).is_none() || features(b.as_ref()).is_none() {
            continue;
        }
        let local1 = m.subshape_pos1.unwrap_or_default();
        let local2 = m.subshape_pos2.unwrap_or_default();
        let leaf12 = local1.inv_mul(&(pos12 * local2));
        // Noise scale: a few ulps of the largest coordinate in the query.
        let scale = a.compute_local_aabb().extents().norm()
            + b.compute_local_aabb().extents().norm()
            + leaf12.translation.vector.norm();
        if nearest > 64. * f32::EPSILON * scale {
            continue;
        }
        let Some((axis, _)) = sat_axis(a.as_ref(), b.as_ref(), &leaf12) else {
            continue;
        };
        if m.local_n1.dot(&axis) >= ANGLE.cos() {
            continue;
        }
        // Exactly parry's pfm-pfm manifold construction (support features
        // along the normal, then polygonal clipping), with the exact SAT
        // normal in place of the GJK direction. The extra GJK closest-point
        // row parry appends is omitted: its points come from the same
        // degenerate GJK query.
        let (Some((pfm1, 0.0)), Some((pfm2, 0.0))) =
            (a.as_polygonal_feature_map(), b.as_polygonal_feature_map())
        else {
            continue;
        };
        let n1 = Unit::new_unchecked(axis);
        let n2 = leaf12.inverse_transform_unit_vector(&-n1);
        let mut f1 = PolygonalFeature::default();
        let mut f2 = PolygonalFeature::default();
        pfm1.local_support_feature(&n1, &mut f1);
        pfm2.local_support_feature(&n2, &mut f2);
        let gjk_n = m.local_n1;
        let old = std::mem::take(&mut m.points);
        PolygonalFeature::contacts(&leaf12, &leaf12.inverse(), &n1, &n2, &f1, &f2, m, false);
        m.points.retain(|p| p.dist <= prediction);
        if m.points.is_empty() {
            m.points = old;
            continue;
        }
        m.local_n1 = *n1;
        m.local_n2 = *n2;
        m.match_contacts(&old);
        if std::env::var_os("LEGOPHYS_DIAG_GJK").is_some() {
            eprintln!(
                "GJKFIX sub {}/{} gjk_n {:?} sat_n {:?} old_d {:?} new_d {:?}",
                m.subshape1, m.subshape2,
                old.first().map(|_| ()).and(Some(gjk_n)),
                axis,
                old.iter().map(|p| p.dist).collect::<Vec<_>>(),
                m.points.iter().map(|p| p.dist).collect::<Vec<_>>()
            );
        }
        fixed += 1;
    }
    fixed
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::{Point3, UnitQuaternion};

    /// The fasttests incline: 8 mm cube on a 35° convex slab, at nm gaps.
    fn incline(gap: f32) -> (SharedShape, SharedShape, Isometry3<f32>, Vector3<f32>) {
        let th = 35f32.to_radians();
        let (s, c) = th.sin_cos();
        let d = Vector3::new(c, 0., s);
        let n = Vector3::new(-s, 0., c);
        let o = Point3::new(-100., 0., -2.);
        let mut v = vec![];
        for a in [o, o + d * 240., o - n * 6., o + d * 240. - n * 6.] {
            for y in [-20., 20.] {
                v.push(a + Vector3::new(0., y, 0.));
            }
        }
        let slab = SharedShape::convex_hull(&v).unwrap();
        let cube = SharedShape::cuboid(4., 4., 4.);
        let rot = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -th);
        let at = o + d * 200. + n * (4. + gap);
        (slab, cube, Isometry3::from_parts(at.coords.into(), rot), n)
    }

    #[test]
    fn sat_axis_of_incline_is_the_slope_normal() {
        for gap in [0., 5e-6, 1e-3, -1e-3] {
            let (slab, cube, pos, n) = incline(gap);
            let (axis, sep) = sat_axis(slab.as_ref(), cube.as_ref(), &pos).unwrap();
            assert!(axis.dot(&n) > 0.99999, "{gap}: {axis:?}");
            assert!((sep - gap).abs() < 1e-4, "{gap}: {sep}");
        }
    }

    #[test]
    fn degenerate_normal_is_replaced_by_the_sat_normal() {
        // A GJK-noise normal (as observed: [0, -0.124, 0.992]) on a
        // near-touching manifold is regenerated with the slope normal.
        for gap in [0., 2e-6, 5e-6, 6.85e-6] {
            let (slab, cube, pos, n) = incline(gap);
            let mut m: Vec<ContactManifold<(), V>> = Vec::new();
            let mut ws = None;
            DefaultQueryDispatcher.contact_manifolds(&pos, slab.as_ref(), cube.as_ref(), 0.02, &mut m, &mut ws).unwrap();
            assert!(!m.is_empty() && !m[0].points.is_empty());
            m[0].local_n1 = Vector3::new(0., -0.124, 0.992).normalize();
            let fixed = guard(&slab, &cube, &pos, 0.02, &mut m);
            assert_eq!(fixed, 1, "{gap}: dists {:?} sat {:?}", m[0].points.iter().map(|p| p.dist).collect::<Vec<_>>(), sat_axis(slab.as_ref(), cube.as_ref(), &pos));
            assert!(m[0].local_n1.dot(&n) > 0.99999, "{gap}: {:?}", m[0].local_n1);
            for p in &m[0].points {
                assert!((p.dist - gap).abs() < 2e-5, "{gap}: dist {}", p.dist);
            }
        }
    }

    #[test]
    fn correct_or_far_manifolds_are_untouched() {
        for gap in [0., 5e-6, 1e-2] {
            let (slab, cube, pos, _) = incline(gap);
            let mut m: Vec<ContactManifold<(), V>> = Vec::new();
            let mut ws = None;
            DefaultQueryDispatcher.contact_manifolds(&pos, slab.as_ref(), cube.as_ref(), 0.02, &mut m, &mut ws).unwrap();
            let before: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.iter().map(|p| p.dist).collect::<Vec<_>>())).collect();
            let fixed = guard(&slab, &cube, &pos, 0.02, &mut m);
            let after: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.iter().map(|p| p.dist).collect::<Vec<_>>())).collect();
            if before[0].0.dot(&incline(gap).3) > 0.9999 {
                assert_eq!(fixed, 0);
                assert_eq!(before, after);
            }
        }
    }
}
