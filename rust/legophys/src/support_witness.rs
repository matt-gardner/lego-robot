//! Face-support witnesses for touching manifolds (catalog piles only).
//!
//! A touching manifold between two polyhedral leaves carries only the deepest
//! feature's points. A flat leaf resting on a face then has support on one
//! edge only: position correction rotates it about that edge, the opposite
//! edge sinks, and the next step flips. Live s14/s17 minimal pairs (0904 hull
//! + 24246p06 tile, `minimal_failed_attempt_s1*`) sink 1.6 mm while chattering
//! at +-5 rad/s. Each vertex of either leaf that lies within `band` of the
//! manifold's face plane (gap measured along the manifold normal from the
//! deepest witness) and whose foot lies on the partner is added as an extra
//! point of the same manifold. Curved leaves are excluded.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::shape::SupportMap;
use rapier3d::parry::query::{ContactManifold, TrackedContact};
use rapier3d::parry::shape::{PackedFeatureId, SharedShape};

const MAX_EXTRA: usize = 12;

/// A cap is flat on the face when 1 - cos(tilt) is below this (~0.26 deg):
/// a geometric degeneracy test, since a flat cap has no unique deepest rim
/// point and parry's cap polygon already spans it.
const FLAT_CAP: f32 = 1e-5;

fn flat_cos() -> f32 {
    FLAT_CAP
}

fn vertices(shape: &SharedShape) -> Vec<Point3<f32>> {
    if let Some(c) = shape.as_cuboid() {
        let h = c.half_extents;
        let mut v = Vec::with_capacity(8);
        for x in [-1f32, 1.] {
            for y in [-1f32, 1.] {
                for z in [-1f32, 1.] {
                    v.push(Point3::new(x * h.x, y * h.y, z * h.z));
                }
            }
        }
        v
    } else if let Some(p) = shape.as_convex_polyhedron() {
        p.points().to_vec()
    } else {
        Vec::new()
    }
}

pub(crate) fn support<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut [ContactManifold<(), D>],
) {
    support_warm(first, second, relative, band, manifolds, &[]);
}

/// Extra witnesses carry no parry feature id, so parry's refresh cannot keep
/// their warm start. Snapshot them before the refresh.
pub(crate) fn snapshot<D: Copy>(manifolds: &[ContactManifold<(), D>]) -> Vec<(u32, u32, Point3<f32>, D)> {
    let mut v = Vec::new();
    for m in manifolds {
        for p in &m.points {
            if p.fid1 == PackedFeatureId::UNKNOWN && p.fid2 == PackedFeatureId::UNKNOWN {
                v.push((m.subshape1, m.subshape2, p.local_p1, p.data));
            }
        }
    }
    v
}

/// As `support`, but a new cylinder rim witness inherits the warm start of
/// last step's witness at the same rim sample (same leaves, within half the
/// 15 deg spacing on a stud cap: 0.3 mm).
pub(crate) fn support_warm<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut [ContactManifold<(), D>],
    prev: &[(u32, u32, Point3<f32>, D)],
) {
    support_filtered(first, second, relative, band, manifolds, prev, |_, _| false);
}

/// `annular(l1, l2)`: either leaf is an annular tube or clipped round leaf.
/// Its parry shape is the solid hull and tube::refine owns its rows (a stud
/// inside the hole touches nothing), so cap witnesses are not produced for
/// it (b740_s758: rim rows of 0903/0904 studs against u151's solid hull).
pub(crate) fn support_filtered<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut [ContactManifold<(), D>],
    prev: &[(u32, u32, Point3<f32>, D)],
    annular: impl Fn(u32, u32) -> bool,
) {
    for m in manifolds.iter_mut() {
        let Some(deep) = m.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)) else { continue };
        if deep.dist > 0.005 {
            continue;
        }
        let (p_ref, d_ref) = (deep.local_p1, deep.dist);
        let Some(n1) = m.local_n1.try_normalize(1e-6) else { continue };
        let Some(l1) = crate::collision::leaf(first, m.subshape1) else { continue };
        let Some(l2) = crate::collision::leaf(second, m.subshape2) else { continue };
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        // A cylinder leaf (stud cap) has no vertices; its deepest point
        // against the manifold plane is its support point along the normal.
        // Without it a tilted cap rocking about two parry witnesses has no
        // row at the rim point that actually goes deepest: s1021 (3710 stud
        // under 925p0b) re-clipped to a witness 1.5 mm from both rows at
        // -18.5 um, and F4 then lifted depth no row had resisted (pump).
        let cyl_pts = |l: &SharedShape, dir: Vector3<f32>| -> Vec<Point3<f32>> {
            let Some(c) = l.as_cylinder() else { return vertices(l) };
            // Cap contacts only (normal within 45 deg of the axis): a side
            // contact is a curved line contact the plane test cannot model
            // (side rows broke rolling and pile_s49/s210/s19).
            let d = dir.try_normalize(1e-6).unwrap_or_default();
            if d.y.abs() < std::f32::consts::FRAC_1_SQRT_2 {
                return Vec::new();
            }
            // A cap flat on the face has no unique deepest rim point; parry's
            // cap polygon already spans it (extra rows broke the seated
            // pressfit pair on the 35 deg slope).
            if 1. - d.y.abs() < flat_cos() {
                return Vec::new();
            }
            // Support point plus the facing cap rim sampled every 15 deg: as
            // the relative tilt azimuth swings the deepest rim point migrates
            // (s1021: 0.8 mm per tick, -5..-13 um at the new point), so the
            // neighbours of the support need rows too. Band/foot filters and
            // MAX_EXTRA (deepest first) select the ones that matter.
            let y = c.half_height.copysign(d.y);
            let s = c.local_support_point(&dir);
            if std::env::var_os("LEGOPHYS_DIAG_RIM_RING").is_none() {
                // Minimal coverage: the deepest rim point and its two 15 deg
                // neighbours (a full ring on a squeezed cap is a set of
                // near-parallel redundant rows: pile_s49 exploded).
                let a0 = s.z.atan2(s.x);
                let mut v = vec![s];
                for k in [-1f32, 1.] {
                    let a = a0 + k * std::f32::consts::PI / 12.;
                    v.push(Point3::new(c.radius * a.cos(), y, c.radius * a.sin()));
                }
                return v;
            }
            let mut v = if std::env::var_os("LEGOPHYS_DIAG_RIM_NO_SUPPORT").is_some() { Vec::new() } else { vec![s] };
            for k in 0..24 {
                let a = k as f32 * std::f32::consts::PI / 12.;
                v.push(Point3::new(c.radius * a.cos(), y, c.radius * a.sin()));
            }
            v
        };
        // Cylinder-cylinder pairs keep the old exclusion (both surfaces
        // curved; the plane test is not a model of either).
        if l1.as_cylinder().is_some() && l2.as_cylinder().is_some() {
            continue;
        }
        let cyl_any = l1.as_cylinder().is_some() || l2.as_cylinder().is_some();
        if cyl_any && annular(m.subshape1, m.subshape2) {
            continue;
        }
        // A cylinder rim point may be deeper than parry's deepest (polygon
        // vertex) witness: it is the exact support (foot-on-partner checked).
        let (deep2, deep1) = (l2.as_cylinder().is_some(), l1.as_cylinder().is_some());
        let mut found: Vec<(f32, Point3<f32>, Point3<f32>)> = Vec::new();
        for v2 in cyl_pts(l2, pos12.inverse_transform_vector(&-n1)) {
            let v1 = pos12 * v2;
            let gap = n1.dot(&(v1 - p_ref));
            if !gap.is_finite() || gap > band || (gap < d_ref - 1e-4 && !deep2) {
                continue;
            }
            let foot = v1 - n1 * gap;
            if (l1.project_local_point(&foot, false).point - foot).norm() > 1e-3 {
                continue;
            }
            found.push((gap, foot, v2));
        }
        let on2 = p_ref + n1 * d_ref;
        for u1 in cyl_pts(l1, n1) {
            let gap = n1.dot(&(on2 - u1));
            if !gap.is_finite() || gap > band || (gap < d_ref - 1e-4 && !deep1) {
                continue;
            }
            let q2 = pos12.inverse_transform_point(&(u1 + n1 * gap));
            if (l2.project_local_point(&q2, false).point - q2).norm() > 1e-3 {
                continue;
            }
            found.push((gap, u1, q2));
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        if std::env::var_os("LEGOPHYS_DIAG_RIM_TOUCH").is_some() {
            found.retain(|f| f.0 <= 0.005);
        }
        found.truncate(MAX_EXTRA);
        let cyl_pair = l1.as_cylinder().is_some() || l2.as_cylinder().is_some();
        let dedup = if cyl_pair && std::env::var_os("LEGOPHYS_DIAG_RIM_RING").is_none() { 0.25 } else { 1e-6 };
        let mut moved = vec![false; m.points.len()];
        if cyl_pair && std::env::var_os("LEGOPHYS_DIAG_RIM_LOG").is_some() {
            eprintln!("RIMFOUND n1 {:?} d_ref_um {:.2} found {:?} existing {:?}", n1.as_slice(), d_ref * 1e3,
                found.iter().map(|f| (f.0 * 1e3, f.1.coords.as_slice().to_vec())).collect::<Vec<_>>(),
                m.points.iter().map(|p| (p.dist * 1e3, p.local_p1.coords.as_slice().to_vec())).collect::<Vec<_>>());
        }
        for (gap, q1, q2) in found {
            if let Some(k) = (0..moved.len()).find(|&k| (m.points[k].local_p1 - q1).norm_squared() < dedup) {
                // A cap rim witness near an existing (polygon-vertex) one: the
                // rim point is the exact support, up to R sin a (1 - cos 12 deg)
                // ~ 16 um deeper on a 17 deg cap (4162p0a on a 3005 stud), so
                // move the existing row onto it instead of dropping it (no
                // extra, redundant row; its warm start is kept).
                if cyl_pair && dedup > 1e-6 && !moved[k] && gap < m.points[k].dist && std::env::var_os("LEGOPHYS_DIAG_RIM_NO_MOVE").is_none() {
                    m.points[k].local_p1 = q1;
                    m.points[k].local_p2 = q2;
                    m.points[k].dist = gap;
                    moved[k] = true;
                }
                continue;
            }
            if cyl_pair && std::env::var_os("LEGOPHYS_DIAG_RIM_LOG").is_some() {
                eprintln!("RIM sub ({},{}) n1 {:?} gap_um {:.2} d_ref_um {:.2} q1 {:?} existing {}", m.subshape1, m.subshape2, n1.as_slice(), gap * 1e3, d_ref * 1e3, q1.coords.as_slice(), m.points.len());
            }
            let mut c = TrackedContact::new(q1, q2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, gap);
            c.data = D::default();
            if cyl_pair && std::env::var_os("LEGOPHYS_DIAG_RIM_COLD").is_none() {
                if let Some(p) = prev.iter().filter(|p| p.0 == m.subshape1 && p.1 == m.subshape2)
                    .map(|p| ((p.2 - q1).norm_squared(), p.3)).filter(|p| p.0 < 0.09)
                    .min_by(|a, b| a.0.total_cmp(&b.0)) {
                    c.data = p.1;
                }
            }
            m.points.push(c);
        }
    }
}

/// Normal of the unique face whose plane holds `p` (within 0.1 um) on a
/// cuboid or convex polyhedron; None at edges/vertices (two or more planes)
/// or for other shapes. parry's cuboid feature query returns Unknown here.
fn face_interior_normal(shape: &SharedShape, p: &Point3<f32>) -> Option<Vector3<f32>> {
    const ON: f32 = 1e-4;
    let mut hit: Option<Vector3<f32>> = None;
    let mut count = 0;
    if let Some(c) = shape.as_cuboid() {
        for i in 0..3 {
            for s in [-1f32, 1.] {
                if (p[i] * s - c.half_extents[i]).abs() < ON {
                    let mut n = Vector3::zeros();
                    n[i] = s;
                    hit = Some(n);
                    count += 1;
                }
            }
        }
    } else if let Some(h) = shape.as_convex_polyhedron() {
        for f in h.faces() {
            let v = h.points()[h.vertices_adj_to_face()[f.first_vertex_or_edge as usize] as usize];
            if f.normal.dot(&(p - v)).abs() < ON {
                hit = Some(f.normal.into_inner());
                count += 1;
            }
        }
    }
    if count == 1 { hit } else { None }
}

/// Cylinder cap on a polyhedral face: parry takes the manifold normal from its
/// polygonal cylinder feature, up to 2.3 deg off the face (17.5 deg cap, tilt
/// azimuth 36 deg: depth -3.6 um vs the true -10 um). When the partner feature
/// at the deepest witness is a face interior, use that face's normal and
/// re-measure every witness against the face plane. Edges/vertices keep
/// parry's closest-feature normal. Off: LEGOPHYS_CAP_FACE_NORMAL_OFF.
pub(crate) fn cap_face_normal<D>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    manifolds: &mut [ContactManifold<(), D>],
    annular: impl Fn(u32, u32) -> bool,
) {
    if std::env::var_os("LEGOPHYS_CAP_FACE_NORMAL_OFF").is_some() {
        return;
    }
    for m in manifolds.iter_mut() {
        let Some(l1) = crate::collision::leaf(first, m.subshape1) else { continue };
        let Some(l2) = crate::collision::leaf(second, m.subshape2) else { continue };
        let (c1, c2) = (l1.as_cylinder().is_some(), l2.as_cylinder().is_some());
        if c1 == c2 || annular(m.subshape1, m.subshape2) {
            continue;
        }
        let Some(k) = (0..m.points.len()).min_by(|&i, &j| m.points[i].dist.total_cmp(&m.points[j].dist)) else { continue };
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        let deep = &m.points[k];
        let (dfid1, dfid2, dp1, dp2) = (deep.fid1, deep.fid2, deep.local_p1, deep.local_p2);
        if c2 {
            // partner (face) is leaf 1
            let Some(n1) = face_interior_normal(l1, &dp1) else { continue };
            if std::env::var_os("LEGOPHYS_DIAG_RIM_LOG").is_some() {
                eprintln!("CAPN dp1 {:?} n1 {:?} -> {:?}", dp1.coords.as_slice(), m.local_n1.as_slice(), n1.as_slice());
            }
            let plane = dp1;
            for p in m.points.iter_mut() {
                let q = pos12 * p.local_p2;
                p.dist = n1.dot(&(q - plane));
                p.local_p1 = q - n1 * p.dist;
            }
            m.local_n1 = n1;
            m.local_n2 = pos12.inverse_transform_vector(&-n1);
        } else {
            let Some(n2) = face_interior_normal(l2, &dp2) else { continue };
            let plane = dp2;
            for p in m.points.iter_mut() {
                let q = pos12.inverse_transform_point(&p.local_p1);
                p.dist = n2.dot(&(q - plane));
                p.local_p2 = q - n2 * p.dist;
            }
            m.local_n2 = n2;
            m.local_n1 = pos12 * -n2;
        }
    }
}

/// Deepest touching rim witness of a tilted cylinder cap against a
/// non-cylinder, non-annular leaf: (cylinder side 0|1, point index, cap axis
/// in that leaf's frame, rim radius). None for side, flat or annular contacts.
pub(crate) fn rim_support<D>(
    first: &SharedShape,
    second: &SharedShape,
    m: &ContactManifold<(), D>,
    annular: bool,
) -> Option<(u8, usize, Vector3<f32>, f32)> {
    if annular {
        return None;
    }
    let l1 = crate::collision::leaf(first, m.subshape1)?;
    let l2 = crate::collision::leaf(second, m.subshape2)?;
    let (side, c, n) = match (l1.as_cylinder(), l2.as_cylinder()) {
        (Some(c), None) => (0u8, c, m.local_n1),
        (None, Some(c)) => (1u8, c, m.local_n2),
        _ => return None,
    };
    let d = n.try_normalize(1e-6)?;
    if d.y.abs() < std::f32::consts::FRAC_1_SQRT_2 || 1. - d.y.abs() < FLAT_CAP {
        return None;
    }
    let mut best: Option<(usize, f32)> = None;
    for (k, p) in m.points.iter().enumerate() {
        if p.dist > 0.005 {
            continue;
        }
        let q = if side == 0 { p.local_p1 } else { p.local_p2 };
        let r = (q.x * q.x + q.z * q.z).sqrt();
        if (r - c.radius).abs() > 1e-3 || (q.y.abs() - c.half_height).abs() > 1e-3 {
            continue;
        }
        if best.map_or(true, |b| p.dist < b.1) {
            best = Some((k, p.dist));
        }
    }
    best.map(|(k, _)| (side, k, Vector3::y(), c.radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::Vector3;
    use rapier3d::parry::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};

    #[test]
    fn tilted_cylinder_cap_gets_rim_rows_around_its_deepest_point() {
        // Stud-like cylinder (r 2.4, half height 0.85) tilted 6 deg over a
        // slab, lowest rim point 10 um into it: the rim support point and its
        // in-band neighbours must be rows (s1021 projection pump).
        let slab = SharedShape::cuboid(50., 5., 50.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = 6f32.to_radians();
        let low = 0.85 * tilt.cos() + 2.4 * tilt.sin();
        let rel = Isometry3::new(Vector3::new(0., 5. + low - 0.010, 0.), Vector3::new(0., 0., tilt));
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.05, &mut ms, &mut None).unwrap();
        support(&slab, &cyl, &rel, 0.05, &mut ms);
        let pts: Vec<_> = ms.iter().flat_map(|m| m.points.iter()).collect();
        let deepest = pts.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
        assert!((deepest + 0.010).abs() < 1e-3, "deepest {deepest}");
        // neighbours within the 50 um band on the low side, beyond the support
        let near = pts.iter().filter(|p| p.dist < 0.04).count();
        assert!(near >= 3, "{:?}", pts.iter().map(|p| (p.local_p2, p.dist)).collect::<Vec<_>>());
        for p in &pts {
            let q = rel * p.local_p2;
            assert!((q.y - 5. - p.dist).abs() < 2e-3, "{} vs {}", q.y - 5., p.dist);
        }
    }

    #[test]
    fn rim_support_moves_polygon_witness_onto_exact_cylinder_depth() {
        // Cap tilted 17.5 deg about an axis 20 deg off the parry polygon
        // vertices: the exact lowest rim point is deeper than any vertex.
        let slab = SharedShape::cuboid(50., 5., 50.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = 17.5f32.to_radians();
        let low = 0.85 * tilt.cos() + 2.4 * tilt.sin();
        // Sweep the tilt azimuth so the exact rim support falls between and
        // near parry's cap-polygon vertices (within the 0.5 mm dedup).
        let mut dropouts = Vec::new();
        for deg in (0..360).step_by(3) {
            let az = (deg as f32).to_radians();
            let axis = Vector3::new(az.cos(), 0., az.sin());
            let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&rapier3d::na::Unit::new_normalize(axis), tilt);
            let rel = Isometry3::from_parts(Vector3::new(0., 5. + low - 0.010, 0.).into(), rot);
            let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
            DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.05, &mut ms, &mut None).unwrap();
            cap_face_normal(&slab, &cyl, &rel, &mut ms, |_, _| false);
            support(&slab, &cyl, &rel, 0.05, &mut ms);
            // Known parry dropout (not fixed here): at az 45 + k*90 the cap
            // manifold is missing and a single zero-distance manifold with a
            // side normal [0.71, 0, 0.71] at a point 9 um below the face is
            // returned instead. Recorded; asserted separately (ignored test).
            let dropout = !ms.iter().any(|m| m.points.iter().any(|p| p.dist < -0.001));
            if dropout {
                eprintln!("az {deg}: parry cap-manifold dropout");
                dropouts.push(deg);
                continue;
            }
            for m in ms.iter().filter(|m| m.points.iter().any(|p| p.dist < -0.001)) {
                let ang = m.local_n1.normalize().dot(&Vector3::y()).clamp(-1., 1.).acos().to_degrees();
                assert!(ang < 0.01, "az {deg}: normal {ang} deg off the face");
            }
            let deepest = ms.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::INFINITY, f32::min);
            assert!((deepest + 0.010).abs() < 2e-4, "az {deg}: deepest {deepest} vs analytic -0.010");
        }
        assert!(dropouts.len() <= 4, "dropouts {dropouts:?}");
    }

    #[test]
    #[ignore = "open parry defect: cylinder cap on a cuboid face at tilt azimuth 135 deg yields no cap manifold (only a zero-distance side-normal manifold)"]
    fn tilted_cap_manifold_exists_at_every_azimuth() {
        let slab = SharedShape::cuboid(50., 5., 50.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = 17.5f32.to_radians();
        let low = 0.85 * tilt.cos() + 2.4 * tilt.sin();
        for deg in (0..360).step_by(3) {
            let az = (deg as f32).to_radians();
            let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&rapier3d::na::Unit::new_normalize(Vector3::new(az.cos(), 0., az.sin())), tilt);
            let rel = Isometry3::from_parts(Vector3::new(0., 5. + low - 0.010, 0.).into(), rot);
            let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
            DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.05, &mut ms, &mut None).unwrap();
            assert!(ms.iter().any(|m| m.points.iter().any(|p| p.dist < -0.001)), "az {deg}: no cap manifold");
        }
    }

    #[test]
    fn cap_over_box_edge_keeps_closest_feature_normal() {
        // Cap tilted 17.5 deg with its lowest rim point past a box edge: the
        // partner feature is the edge, so the parry normal is kept.
        let slab = SharedShape::cuboid(2., 5., 50.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = 17.5f32.to_radians();
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -tilt);
        // cap lowest towards +x, beyond the x = 2 edge: the box edge bites
        // the cap face 10 um
        let rel = Isometry3::from_parts(Vector3::new(2.6, 5. - 0.01 - 0.6 * tilt.sin() + 0.85 * tilt.cos(), 0.).into(), rot);
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.05, &mut ms, &mut None).unwrap();
        let before: Vec<_> = ms.iter().map(|m| (m.local_n1, m.points.iter().map(|p| (p.fid1.is_face(), p.dist)).collect::<Vec<_>>())).collect();
        cap_face_normal(&slab, &cyl, &rel, &mut ms, |_, _| false);
        for (m, (n, pts)) in ms.iter().zip(&before) {
            let deep_face = pts.iter().min_by(|a, b| a.1.total_cmp(&b.1)).map(|p| p.0);
            if deep_face == Some(false) {
                assert_eq!(m.local_n1, *n, "edge contact normal must be unchanged");
            }
        }
        assert!(before.iter().any(|(_, pts)| pts.iter().min_by(|a, b| a.1.total_cmp(&b.1)).is_some_and(|p| !p.0)),
            "fixture must produce an edge/vertex deepest feature: {before:?}");
    }

    #[test]
    fn tilted_tile_sunk_into_slab_gets_far_edge_support() {
        // 8x3.2x8 tile tilted 0.02 rad, one edge 0.5 mm into a slab top: the
        // whole near side (and the far side, 0.16 mm higher) must be supported.
        let slab = SharedShape::cuboid(50., 5., 50.);
        let tile = SharedShape::cuboid(4., 1.6, 4.);
        let tilt = 0.02f32;
        let y = 5. + 1.6 * tilt.cos() + 4. * tilt.sin() - 0.5;
        let rel = Isometry3::new(Vector3::new(0., y, 0.), Vector3::new(0., 0., tilt));
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*tile, 0.5, &mut ms, &mut None).unwrap();
        support(&slab, &tile, &rel, 0.5, &mut ms);
        let pts: Vec<_> = ms.iter().flat_map(|m| m.points.iter()).collect();
        // both x-edges of the tile bottom are represented
        let xs: Vec<f32> = pts.iter().map(|p| p.local_p2.x).collect();
        assert!(xs.iter().any(|&x| x > 3.9) && xs.iter().any(|&x| x < -3.9), "{xs:?}");
        for p in &pts {
            let q = rel * p.local_p2;
            assert!((q.y - 5. - p.dist).abs() < 2e-3, "{} vs {}", q.y - 5., p.dist);
        }
    }
}
