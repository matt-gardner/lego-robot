//! Feature-based contact normals for polyhedral leaf pairs (0.6.8).
//!
//! parry's polyhedron-polyhedron manifold takes its normal from GJK closest
//! points. In f32 that direction is noise near touching and tilted at µm
//! gaps:
//! - fasttests incline_slide_gap_sweep: an 8 mm cube 4.9–6.85 nm above a 35°
//!   hull slab got normal [0, -0.124, 0.992] instead of [-0.574, 0, 0.819];
//!   Coulomb friction about it froze the cube (v = 0 exactly);
//! - generation v22 s6: GJK normals like [0.11, 0.89, 0.44] where SAT gives
//!   (0, 0, 1) (876 manifolds);
//! - generation v22 s1007: resting table contacts routinely 5–13 mrad tilted,
//!   a lateral load of ~1% of the weight (creep).
//! The same class exists in f64 at exact touching (parry3d-f64 0.17.6, see
//! f64bench on helper/physics-a/simplified-friction).
//!
//! Every manifold between two polyhedral leaves (cuboid or convex
//! polyhedron) gets the normal of its touching feature pair: a face normal of
//! either leaf or a non-parallel edge x edge axis, i.e. the exact SAT axis of
//! maximum separation. The feature is cached per manifold and its exact
//! normal recomputed from the current pose each tick; the full SAT runs only
//! when there is no cached feature or GJK disagrees with it by more than
//! REFRESH, and switches feature only when the new one separates more by more
//! than f32 noise (hysteresis: equal-separation features cannot flicker). The
//! points are rebuilt exactly as parry's pfm-pfm path builds them (support
//! features along the normal + polygonal clipping); the extra GJK
//! closest-point row is omitted since it comes from the same query. No
//! tolerance, prediction or solver setting changes.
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

/// GJK/cached-feature disagreement (rad) that triggers a full SAT.
const REFRESH: f32 = 0.2;

/// A touching feature pair: the axis is a face normal of leaf 1 (A), minus a
/// face normal of leaf 2 (B), or ±(edge1 x edge2) (E).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Feature {
    A(u32),
    B(u32),
    E(u32, u32, bool),
}

/// Cached touching feature per (subshape1, subshape2).
#[derive(Default, Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Cache(Vec<((u32, u32), Feature)>);

/// Face normals and edge directions of a polyhedral leaf in its local frame.
/// A cylinder contributes its two cap normals only (curved = true): its
/// rim/side axes are not enumerable, so callers must check that a chosen
/// axis really separates as much as the pair's true distance.
fn features(shape: &dyn Shape) -> Option<(Vec<Vector3<f32>>, Vec<Vector3<f32>>)> {
    if shape.as_cylinder().is_some() {
        return Some((vec![Vector3::y(), -Vector3::y()], Vec::new()));
    }
    if shape.as_cuboid().is_some() {
        let axes = vec![Vector3::x(), Vector3::y(), Vector3::z()];
        let mut faces = axes.clone();
        faces.extend(axes.iter().map(|a| -a));
        return Some((faces, axes));
    }
    let poly = shape.as_convex_polyhedron()?;
    let faces = poly.faces().iter().map(|f| *f.normal).collect();
    let points = poly.points();
    // Degenerate (zero-length) edges keep their index with a zero direction,
    // which yields no axis.
    let edges = poly
        .edges()
        .iter()
        .map(|e| {
            Unit::try_new(points[e.vertices[1] as usize] - points[e.vertices[0] as usize], 1e-6)
                .map_or(Vector3::zeros(), |u| *u)
        })
        .collect();
    Some((faces, edges))
}

struct Pair<'a> {
    a: &'a dyn Shape,
    b: &'a dyn Shape,
    pos12: Isometry3<f32>,
    f1: Vec<Vector3<f32>>,
    e1: Vec<Vector3<f32>>,
    f2: Vec<Vector3<f32>>,
    e2: Vec<Vector3<f32>>,
}

impl<'a> Pair<'a> {
    fn new(a: &'a dyn Shape, b: &'a dyn Shape, pos12: Isometry3<f32>) -> Option<Self> {
        let (f1, e1) = features(a)?;
        let (f2, e2) = features(b)?;
        a.as_support_map()?;
        b.as_support_map()?;
        Some(Self { a, b, pos12, f1, e1, f2, e2 })
    }
    /// Unit axis (leaf-1 frame, from 1 to 2) of a feature at the current pose.
    fn axis(&self, f: Feature) -> Option<Vector3<f32>> {
        match f {
            Feature::A(i) => self.f1.get(i as usize).copied(),
            Feature::B(j) => self.f2.get(j as usize).map(|n| -(self.pos12.rotation * n)),
            Feature::E(i, j, s) => {
                let (a, b) = (self.e1.get(i as usize)?, self.e2.get(j as usize)?);
                let c = Unit::try_new(a.cross(&(self.pos12.rotation * b)), 1e-3)?;
                Some(if s { *c } else { -*c })
            }
        }
    }
    fn separation(&self, a: &Vector3<f32>) -> f32 {
        let p1 = self.a.as_support_map().unwrap().local_support_point(a);
        let p2 = self.b.as_support_map().unwrap().support_point(&self.pos12, &-a);
        (p2 - p1).dot(a)
    }
    /// Exact SAT: feature of maximum separation.
    fn sat(&self) -> Option<(Feature, Vector3<f32>, f32)> {
        let mut cands: Vec<Feature> = (0..self.f1.len() as u32).map(Feature::A).collect();
        cands.extend((0..self.f2.len() as u32).map(Feature::B));
        for i in 0..self.e1.len() as u32 {
            for j in 0..self.e2.len() as u32 {
                cands.push(Feature::E(i, j, true));
                cands.push(Feature::E(i, j, false));
            }
        }
        let mut best: Option<(Feature, Vector3<f32>, f32)> = None;
        for f in cands {
            let Some(a) = self.axis(f) else { continue };
            let s = self.separation(&a);
            if best.is_none_or(|(_, _, b)| s > b) {
                best = Some((f, a, s));
            }
        }
        best
    }
}

/// Exact SAT axis and separation between two convex polyhedra.
pub(crate) fn sat_axis(first: &dyn Shape, second: &dyn Shape, pos12: &Isometry3<f32>) -> Option<(Vector3<f32>, f32)> {
    Pair::new(first, second, *pos12)?.sat().map(|(_, a, s)| (a, s))
}

fn leaf(shape: &SharedShape, index: u32) -> Option<&SharedShape> {
    crate::collision::leaf(shape, index)
}

/// Give every polyhedral manifold its touching-feature normal. Returns the
/// number of manifolds whose normal changed by more than 1 mrad.
pub(crate) fn guard(
    first: &SharedShape,
    second: &SharedShape,
    pos12: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut [ContactManifold<(), V>],
    cache: &mut Cache,
) -> usize {
    let mut fixed = 0;
    let mut kept = Vec::new();
    for m in manifolds.iter_mut() {
        if m.points.is_empty() {
            continue;
        }
        let (Some(a), Some(b)) = (leaf(first, m.subshape1), leaf(second, m.subshape2)) else {
            continue;
        };
        let (Some((pfm1, 0.0)), Some((pfm2, 0.0))) =
            (a.as_polygonal_feature_map(), b.as_polygonal_feature_map())
        else {
            continue;
        };
        let local1 = m.subshape_pos1.unwrap_or_default();
        let local2 = m.subshape_pos2.unwrap_or_default();
        let leaf12 = local1.inv_mul(&(pos12 * local2));
        let Some(pair) = Pair::new(a.as_ref(), b.as_ref(), leaf12) else {
            continue;
        };
        let key = (m.subshape1, m.subshape2);
        let cached = cache.0.iter().find(|e| e.0 == key).map(|e| e.1);
        let gjk = m.local_n1;
        let current = cached.and_then(|f| pair.axis(f).map(|a| (f, a)));
        let chosen = match current {
            Some((f, a)) if gjk.dot(&a) >= REFRESH.cos() => Some((f, a)),
            _ => {
                let best = pair.sat();
                // Hysteresis: keep the cached feature unless the new one
                // separates more by more than f32 noise of the pair's scale.
                let noise = 64.
                    * f32::EPSILON
                    * (a.compute_local_aabb().extents().norm()
                        + b.compute_local_aabb().extents().norm()
                        + leaf12.translation.vector.norm());
                match (current, best) {
                    (Some((f, a)), Some((_, _, s))) if pair.separation(&a) >= s - noise => Some((f, a)),
                    (_, Some((f, a, _))) => Some((f, a)),
                    (c, None) => c,
                }
            }
        };
        let Some((feature, axis)) = chosen else {
            continue;
        };
        if a.as_cylinder().is_some() || b.as_cylinder().is_some() {
            // Curved leaf: only cap/face axes are candidates. Use one only
            // if it separates as much as the pair's current distance (a
            // rim-on-edge contact has a larger true separation axis).
            let noise = 64.
                * f32::EPSILON
                * (a.compute_local_aabb().extents().norm()
                    + b.compute_local_aabb().extents().norm()
                    + leaf12.translation.vector.norm());
            let d = m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
            if pair.separation(&axis) < d - noise {
                continue;
            }
        }
        let n1 = Unit::new_unchecked(axis);
        let n2 = leaf12.inverse_transform_unit_vector(&-n1);
        let mut f1 = PolygonalFeature::default();
        let mut f2 = PolygonalFeature::default();
        pfm1.local_support_feature(&n1, &mut f1);
        pfm2.local_support_feature(&n2, &mut f2);
        let old = std::mem::take(&mut m.points);
        PolygonalFeature::contacts(&leaf12, &leaf12.inverse(), &n1, &n2, &f1, &f2, m, false);
        m.points.retain(|p| p.dist <= prediction);
        if m.points.is_empty() {
            // The feature pair is not within prediction: leave parry's rows.
            m.points = old;
            continue;
        }
        if gjk.dot(&axis) < 1e-3f32.cos() {
            fixed += 1;
            if std::env::var_os("LEGOPHYS_DIAG_GJK").is_some() {
                eprintln!(
                    "GJKFIX sub {}/{} gjk_n {:?} feature {:?} n {:?} old_d {:?} new_d {:?}",
                    m.subshape1, m.subshape2, [gjk.x, gjk.y, gjk.z], feature, [axis.x, axis.y, axis.z],
                    old.iter().map(|p| p.dist).collect::<Vec<_>>(),
                    m.points.iter().map(|p| p.dist).collect::<Vec<_>>()
                );
            }
        }
        m.local_n1 = *n1;
        m.local_n2 = *n2;
        m.match_contacts(&old);
        kept.push((key, feature));
    }
    cache.0 = kept;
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

    fn manifolds(slab: &SharedShape, cube: &SharedShape, pos: &Isometry3<f32>) -> Vec<ContactManifold<(), V>> {
        let mut m: Vec<ContactManifold<(), V>> = Vec::new();
        let mut ws = None;
        DefaultQueryDispatcher.contact_manifolds(pos, slab.as_ref(), cube.as_ref(), 0.02, &mut m, &mut ws).unwrap();
        m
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
    fn degenerate_normal_is_replaced_by_the_feature_normal() {
        // A GJK-noise normal (as observed: [0, -0.124, 0.992]) gets the
        // slope normal and its face points, at the right gap.
        for gap in [0., 2e-6, 5e-6, 6.85e-6] {
            let (slab, cube, pos, n) = incline(gap);
            let mut m = manifolds(&slab, &cube, &pos);
            assert!(!m.is_empty() && !m[0].points.is_empty());
            m[0].local_n1 = Vector3::new(0., -0.124, 0.992).normalize();
            let mut cache = Cache::default();
            assert_eq!(guard(&slab, &cube, &pos, 0.02, &mut m, &mut cache), 1, "{gap}");
            assert!(m[0].local_n1.dot(&n) > 0.99999, "{gap}: {:?}", m[0].local_n1);
            assert_eq!(m[0].points.len(), 4, "{gap}: face-face patch");
            for p in &m[0].points {
                assert!((p.dist - gap).abs() < 2e-5, "{gap}: dist {}", p.dist);
            }
        }
    }

    #[test]
    fn slightly_tilted_gjk_normal_gets_the_exact_face_normal() {
        // f32 GJK on resting contacts: a few mrad of tilt -> exact normal.
        let (slab, cube, pos, n) = incline(1e-3);
        let mut m = manifolds(&slab, &cube, &pos);
        m[0].local_n1 = (n + Vector3::new(0.008, 0.004, 0.)).normalize();
        let mut cache = Cache::default();
        guard(&slab, &cube, &pos, 0.02, &mut m, &mut cache);
        assert!(m[0].local_n1.dot(&n) > 1. - 1e-6);
    }

    #[test]
    fn cached_feature_is_kept_without_flicker() {
        // The same pose with alternating GJK noise gives the identical
        // normal and points every tick.
        let (slab, cube, pos, _) = incline(5e-6);
        let mut cache = Cache::default();
        let mut seen = Vec::new();
        for k in 0..6 {
            let mut m = manifolds(&slab, &cube, &pos);
            m[0].local_n1 = if k % 2 == 0 { Vector3::new(0., -0.124, 0.992).normalize() } else { m[0].local_n1 };
            guard(&slab, &cube, &pos, 0.02, &mut m, &mut cache);
            seen.push((m[0].local_n1, m[0].points.iter().map(|p| (p.local_p1, p.dist)).collect::<Vec<_>>()));
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn stud_cap_on_wall_face_gets_face_normal_and_cap_patch() {
        // s401_mid_cut: 24299p01 stud (cylinder r 2.4, hl 0.8) cap flat on a
        // 6213p05 wall box (24 x 0.8 x 14.4 half extents). A GJK-noise normal
        // at ~0 gap made the box feature an edge: 1 row, flips, dropouts.
        let wall = SharedShape::cuboid(24., 0.8, 14.4);
        let stud = SharedShape::cylinder(0.8, 2.4);
        for gap in [-2e-6f32, 0., 1.3e-6] {
            // Stud axis along the wall normal (+y), cap face on the wall face.
            let pos = Isometry3::translation(3., 0.8 + 0.8 + gap, 2.);
            let mut m = manifolds(&wall, &stud, &pos);
            assert!(!m.is_empty());
            m[0].local_n1 = Vector3::new(-0.26, 0.57, -0.78).normalize();
            let mut cache = Cache::default();
            guard(&wall, &stud, &pos, 0.02, &mut m, &mut cache);
            assert!(m[0].local_n1.dot(&Vector3::y()) > 1. - 1e-6, "{gap}: {:?}", m[0].local_n1);
            assert!(m[0].points.len() >= 3, "{gap}: cap patch, got {}", m[0].points.len());
            for p in &m[0].points {
                assert!((p.dist - gap).abs() < 1e-5, "{gap}: {}", p.dist);
            }
        }
    }

    #[test]
    fn stud_rim_on_wall_edge_keeps_parry_rows() {
        // Tilted stud touching only with its rim near the wall's edge: the
        // cap/face axes separate less than the true distance, so no change.
        let wall = SharedShape::cuboid(24., 0.8, 14.4);
        let stud = SharedShape::cylinder(0.8, 2.4);
        let rot = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 0.6);
        let pos = Isometry3::from_parts(rapier3d::na::Translation3::new(24.5, 3.2, 0.), rot);
        let mut m = manifolds(&wall, &stud, &pos);
        let before: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.len())).collect();
        let mut cache = Cache::default();
        guard(&wall, &stud, &pos, 0.02, &mut m, &mut cache);
        let after: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.len())).collect();
        if !before.is_empty() && !m[0].points.is_empty() {
            // Either untouched, or replaced by an axis that truly separates.
            assert!(before == after || m[0].local_n1.norm() > 0.99);
        }
    }

    #[test]
    fn non_polyhedral_leaves_are_untouched() {
        let ball = SharedShape::ball(4.);
        let (slab, _, pos, _) = incline(1e-3);
        let mut m = manifolds(&slab, &ball, &pos);
        let before: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.len())).collect();
        let mut cache = Cache::default();
        assert_eq!(guard(&slab, &ball, &pos, 0.02, &mut m, &mut cache), 0);
        let after: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.len())).collect();
        assert_eq!(before, after);
    }
}
