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
    #[ignore = "open producer defect: parry's cap-on-face manifold normal is 2.3 deg off the face at az 36 (n1 [0.030, 0.999, 0.026]), so the support and depth are measured against the wrong plane (-3.6 um vs -10 um)"]
    fn rim_support_moves_polygon_witness_onto_exact_cylinder_depth() {
        // Cap tilted 17.5 deg about an axis 20 deg off the parry polygon
        // vertices: the exact lowest rim point is deeper than any vertex.
        let slab = SharedShape::cuboid(50., 5., 50.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = 17.5f32.to_radians();
        let low = 0.85 * tilt.cos() + 2.4 * tilt.sin();
        // Sweep the tilt azimuth so the exact rim support falls between and
        // near parry's cap-polygon vertices (within the 0.5 mm dedup).
        for deg in (0..90).step_by(3) {
            let az = (deg as f32).to_radians();
            let axis = Vector3::new(az.cos(), 0., az.sin());
            let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&rapier3d::na::Unit::new_normalize(axis), tilt);
            let rel = Isometry3::from_parts(Vector3::new(0., 5. + low - 0.010, 0.).into(), rot);
            let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
            DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.05, &mut ms, &mut None).unwrap();
            support(&slab, &cyl, &rel, 0.05, &mut ms);
            let deepest = ms.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::INFINITY, f32::min);
            assert!((deepest + 0.010).abs() < 2e-4, "az {deg}: deepest {deepest} vs analytic -0.010");
        }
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
