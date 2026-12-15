//! Exact witnesses for solid-cylinder leaves against polyhedral leaves (0.6.9).
//!
//! parry 0.17 builds cylinder-vs-polyhedron manifolds from GJK closest points
//! plus `Cylinder::local_support_feature`, which approximates a cap by a square
//! whose orientation follows the (x, z) projection of the query direction and
//! the curved side by one segment (polygonal_feature_map.rs). Near touching the
//! GJK direction is f32 noise, so the cap square spins and the polyhedron's
//! support feature flips between face and edge tick to tick. After F1 scoping
//! (helper/physics-a/f1-scope 19ee12c) curved-leaf manifolds are the only ones
//! still regenerated from scratch, and that regeneration still drives creep:
//! pile_s208_full_cold_creep 0.476 mm (k=1) vs 0.096 with no regeneration.
//!
//! Here a manifold between a solid cylinder leaf (y axis, radius r, half height
//! h) and a cuboid or convex-polyhedron leaf gets:
//! - normal: the exact separating axis over the polyhedron's face normals and
//!   the cylinder's two cap normals (+-y), chosen by maximum separation with
//!   exact support maps; used only if it separates at least as much as the
//!   pair's current distance (otherwise the true axis is a rim/side x edge
//!   axis that is not enumerable here, and parry's rows are kept);
//! - cylinder feature along that normal, exact in the cylinder frame:
//!   * cap flat against a face (|n.y| > COS_FLAT): the square inscribed in the
//!     cap rim at FIXED azimuths 0/90/180/270 deg (vertices on the rim circle
//!     x^2+z^2 = r^2, y = +-h); fixed orientation makes it tick-invariant;
//!   * side flat against a face (|n.y| < SIN_FLAT): the generator segment
//!     {(r cos a, y, r sin a) | |y| <= h} at the support azimuth a of -n;
//!   * otherwise (tilted, rim contact): parry's rows are kept;
//! - points: parry's own polygonal clipping (PolygonalFeature::contacts) of that
//!   feature against the polyhedron's support feature along the normal.
//! Cached curved-leaf witnesses stay current each tick (no stale body-fixed
//! point, the F1 concern), and nothing else (tolerance, prediction, solver)
//! changes. Annular tubes (bore > 0) are left to tube::refine.
use rapier3d::{
    na::{Isometry3, Point3, Unit, Vector3},
    parry::{
        query::ContactManifold,
        shape::{Cylinder, PackedFeatureId, PolygonalFeature, Shape, SharedShape, SupportMap},
    },
};

type V = Vector3<f64>;

/// Flat-contact classification of the normal against the cylinder axis
/// (cylinder frame): a cap patch within 1 mrad of the axis, a side line within
/// 1 mrad of perpendicular. Anything between is a rim contact, left to parry.
const COS_FLAT: f32 = 0.999_999_5;
const SIN_FLAT: f32 = 1e-3;

fn faces(shape: &dyn Shape) -> Option<Vec<Vector3<f32>>> {
    if shape.as_cuboid().is_some() {
        return Some(vec![Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y(), Vector3::z(), -Vector3::z()]);
    }
    Some(shape.as_convex_polyhedron()?.faces().iter().map(|f| *f.normal).collect())
}

/// Separation along unit `a` (frame of `first`, from first to second).
fn separation(first: &dyn SupportMap, second: &dyn SupportMap, pos12: &Isometry3<f32>, a: &Vector3<f32>) -> f32 {
    (second.support_point(pos12, &-a) - first.local_support_point(a)).dot(a)
}

fn cylinder_feature(c: &Cylinder, dir: &Vector3<f32>, out: &mut PolygonalFeature) -> bool {
    if dir.y.abs() > COS_FLAT {
        let y = c.half_height.copysign(dir.y);
        let r = c.radius;
        out.vertices = [Point3::new(r, y, 0.), Point3::new(0., y, r), Point3::new(-r, y, 0.), Point3::new(0., y, -r)];
        out.num_vertices = 4;
        let (base, face) = if dir.y < 0. { (1, 9) } else { (11, 19) };
        out.vids = [0, 2, 4, 6].map(|i| PackedFeatureId::vertex(base + i));
        out.eids = [1, 3, 5, 7].map(|i| PackedFeatureId::edge(base + i));
        out.fid = PackedFeatureId::face(face);
        return true;
    }
    if dir.y.abs() < SIN_FLAT {
        let Some(d2) = rapier3d::na::Vector2::new(dir.x, dir.z).try_normalize(1e-6) else { return false };
        let (x, z) = (d2.x * c.radius, d2.y * c.radius);
        out.vertices[0] = Point3::new(x, -c.half_height, z);
        out.vertices[1] = Point3::new(x, c.half_height, z);
        out.num_vertices = 2;
        out.vids = [1, 11, 11, 11].map(PackedFeatureId::vertex);
        out.eids = [0; 4].map(PackedFeatureId::edge);
        out.fid = PackedFeatureId::face(0);
        return true;
    }
    false
}

fn leaf(shape: &SharedShape, index: u32) -> Option<&SharedShape> {
    crate::collision::leaf(shape, index)
}

/// Rebuild solid-cylinder vs polyhedron manifolds with exact witnesses.
/// `is_annulus(side, subshape)` excludes annular-tube leaves. Returns the number
/// of manifolds rebuilt.
pub(crate) fn refine(
    first: &SharedShape,
    second: &SharedShape,
    pos12: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut [ContactManifold<(), V>],
    is_annulus: impl Fn(bool, u32) -> bool,
) -> usize {
    let mut rebuilt = 0;
    for m in manifolds.iter_mut() {
        if m.points.is_empty() {
            continue;
        }
        let (Some(l1), Some(l2)) = (leaf(first, m.subshape1), leaf(second, m.subshape2)) else { continue };
        // Orient so that `cyl` is the cylinder leaf and `poly` the polyhedron.
        let (cyl_first, c, poly) = match (l1.as_cylinder(), l2.as_cylinder()) {
            (Some(c), None) if !is_annulus(true, m.subshape1) => (true, c, l2),
            (None, Some(c)) if !is_annulus(false, m.subshape2) => (false, c, l1),
            _ => continue,
        };
        let Some(pf) = faces(poly.as_ref()) else { continue };
        let Some(poly_sm) = poly.as_support_map() else { continue };
        let Some((pfm, 0.0)) = poly.as_polygonal_feature_map() else { continue };
        let local1 = m.subshape_pos1.unwrap_or_default();
        let local2 = m.subshape_pos2.unwrap_or_default();
        let leaf12 = local1.inv_mul(&(pos12 * local2));
        // Work in the polyhedron's frame: n points from polyhedron to cylinder.
        let pc = if cyl_first { leaf12.inverse() } else { leaf12 };
        let mut best: Option<(Vector3<f32>, f32)> = None;
        let mut consider = |a: Vector3<f32>| {
            let s = separation(poly_sm, c, &pc, &a);
            if best.is_none_or(|(_, b)| s > b) {
                best = Some((a, s));
            }
        };
        for n in &pf {
            consider(*n);
        }
        for s in [1f32, -1.] {
            // Cylinder cap normal (+-y in the cylinder frame), as a polyhedron-frame
            // axis from the polyhedron toward the cylinder.
            consider(-(pc.rotation * (Vector3::y() * s)));
        }
        let Some((n, sep)) = best else { continue };
        let d = m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
        let noise = 64. * f32::EPSILON * (poly.compute_local_aabb().extents().norm() + 2. * c.radius.max(c.half_height) + pc.translation.vector.norm());
        if sep < d - noise {
            continue;
        }
        let n_cyl = pc.inverse_transform_vector(&-n); // cylinder frame, toward the polyhedron
        let mut fc = PolygonalFeature::default();
        if !cylinder_feature(c, &n_cyl, &mut fc) {
            continue;
        }
        let un = Unit::new_unchecked(n);
        let mut fp = PolygonalFeature::default();
        pfm.local_support_feature(&un, &mut fp);
        // Manifold orientation: leaf 1 first, normal n1 (leaf-1 frame) points
        // from leaf 1 to leaf 2; n2 is its opposite in the leaf-2 frame.
        // Polyhedron frame normal toward the cylinder is n; cylinder frame
        // normal toward the polyhedron is n_cyl.
        let (n1, f1, f2) = if cyl_first { (n_cyl, &fc, &fp) } else { (n, &fp, &fc) };
        let n1u = Unit::new_unchecked(n1);
        let n2u = Unit::new_unchecked(leaf12.inverse_transform_vector(&-n1));
        let old = std::mem::take(&mut m.points);
        PolygonalFeature::contacts(&leaf12, &leaf12.inverse(), &n1u, &n2u, f1, f2, m, false);
        m.points.retain(|p| p.dist <= prediction);
        if m.points.is_empty() {
            m.points = old;
            continue;
        }
        m.local_n1 = n1;
        m.local_n2 = *n2u;
        m.match_contacts(&old);
        rebuilt += 1;
    }
    rebuilt
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::UnitQuaternion;
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};

    fn manifolds(a: &SharedShape, b: &SharedShape, pos: &Isometry3<f32>) -> Vec<ContactManifold<(), V>> {
        let mut m = Vec::new();
        let mut ws = None;
        DefaultQueryDispatcher.contact_manifolds(pos, a.as_ref(), b.as_ref(), 0.02, &mut m, &mut ws).unwrap();
        m
    }

    #[test]
    fn stud_cap_on_box_face_gets_fixed_square_patch_and_face_normal() {
        // Box (first) below a stud cylinder whose cap rests on the box top face.
        let table = SharedShape::cuboid(20., 20., 2.);
        let stud = SharedShape::cylinder(0.85, 2.4);
        for gap in [-5e-3f32, -1e-6, 0., 2e-6] {
            // Cylinder axis along table normal z: rotate y -> z.
            let rot = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::FRAC_PI_2);
            let pos = Isometry3::from_parts(rapier3d::na::Translation3::new(3., -2., 2. + 0.85 + gap), rot);
            let mut m = manifolds(&table, &stud, &pos);
            assert!(!m.is_empty());
            // Noise normal, as GJK gives near touching.
            m[0].local_n1 = Vector3::new(0.3, -0.2, 0.93).normalize();
            assert_eq!(refine(&table, &stud, &pos, 0.02, &mut m, |_, _| false), 1, "{gap}");
            assert!(m[0].local_n1.dot(&Vector3::z()) > 1. - 1e-6, "{gap}: {:?}", m[0].local_n1);
            assert_eq!(m[0].points.len(), 4, "{gap}");
            for p in &m[0].points {
                assert!((p.dist - gap).abs() < 1e-5, "{gap}: {}", p.dist);
            }
            // Tick invariance: a second pass gives the identical points.
            let before: Vec<_> = m[0].points.iter().map(|p| (p.local_p1, p.local_p2)).collect();
            m[0].local_n1 = Vector3::new(-0.1, 0.25, 0.96).normalize();
            refine(&table, &stud, &pos, 0.02, &mut m, |_, _| false);
            let after: Vec<_> = m[0].points.iter().map(|p| (p.local_p1, p.local_p2)).collect();
            assert_eq!(before, after);
        }
    }

    #[test]
    fn lying_cylinder_side_on_box_face_gets_generator_line() {
        let table = SharedShape::cuboid(100., 100., 10.);
        let cyl = SharedShape::cylinder(16.4, 7.6);
        // Lying: axis y horizontal, side on the table top (z = 10).
        let pos = Isometry3::translation(0., 0., 10. + 7.6 - 0.005);
        let mut m = manifolds(&table, &cyl, &pos);
        assert!(!m.is_empty());
        assert_eq!(refine(&table, &cyl, &pos, 0.02, &mut m, |_, _| false), 1);
        assert!(m[0].local_n1.dot(&Vector3::z()) > 1. - 1e-6);
        assert_eq!(m[0].points.len(), 2);
        let ys: Vec<f32> = m[0].points.iter().map(|p| p.local_p2.y).collect();
        assert!(ys.iter().any(|y| (y - 16.4).abs() < 1e-3) && ys.iter().any(|y| (y + 16.4).abs() < 1e-3), "{ys:?}");
    }

    #[test]
    fn tilted_rim_contact_and_annuli_are_left_to_parry() {
        let table = SharedShape::cuboid(100., 100., 10.);
        let cyl = SharedShape::cylinder(5., 4.);
        let rot = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 0.6);
        let pos = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., 10. + 5.6), rot);
        let mut m = manifolds(&table, &cyl, &pos);
        let before: Vec<_> = m.iter().map(|m| (m.local_n1, m.points.len())).collect();
        assert_eq!(refine(&table, &cyl, &pos, 0.02, &mut m, |_, _| false), 0);
        assert_eq!(before, m.iter().map(|m| (m.local_n1, m.points.len())).collect::<Vec<_>>());
        let pos = Isometry3::translation(0., 0., 10. + 7.6 - 0.005);
        let cyl = SharedShape::cylinder(16.4, 7.6);
        let mut m = manifolds(&table, &cyl, &pos);
        assert_eq!(refine(&table, &cyl, &pos, 0.02, &mut m, |_, _| true), 0);
    }
}
