//! Rows on an internal seam of a compound body (shared producer law).
//!
//! Flush cuboid leaves of one part (a 3003's top plate, z -1.6..0, and its
//! side wall, z -9.6..-1.6, share the outer face y = 8) form an internal seam
//! edge. A GJK witness on that edge gets the leaf's EDGE normal although the
//! union is a flat face there: arm jaw rows tilted 17 deg (stack_press grasp),
//! pile rows 1.3-15 deg at <= 10 um (seam_scan.py: s1446 3068bpgc 15.1 deg at
//! -0.21 um, 2431 6.6/12.5 deg, s1351 14719 13.5 deg).
//!
//! Exact law: at a witness on a cuboid leaf that also lies on the closed
//! boundary of another cuboid leaf of the same body, the union's outward
//! normal cone lies within the intersection of the leaves' active-face cones.
//! If exactly one face normal is common it is the union's face normal; the
//! single-point row is rebuilt with it (gap measured along it, witness on the
//! face plane). No common normal (a crease) or no other leaf: parry's row is
//! kept. Cuboid leaves only; tolerance face_normal::INSIDE. Either side.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::query::ContactManifold;
use rapier3d::parry::shape::Shape;

fn active(he: &Vector3<f32>, p: &Point3<f32>, tol: f32) -> Option<Vec<Vector3<f32>>> {
    let mut out = Vec::new();
    for k in 0..3 {
        if p[k].abs() > he[k] + tol {
            return None;
        }
        if p[k].abs() >= he[k] - tol {
            let mut n = Vector3::zeros();
            n[k] = p[k].signum();
            out.push(n);
        }
    }
    Some(out)
}

/// The single common outward face normal (body frame) at a body-frame point
/// on cuboid leaf `a`; None when no other cuboid leaf contains the point,
/// Some(None) when the common set is not exactly one normal.
pub(crate) fn seam_normal(leaves: &[(Isometry3<f32>, Vector3<f32>)], a: usize, p: &Point3<f32>) -> Option<Option<Vector3<f32>>> {
    let tol = crate::face_normal::INSIDE;
    let (pa, ha) = &leaves[a];
    let mut common: Vec<Vector3<f32>> = active(ha, &pa.inverse_transform_point(p), tol)?.into_iter().map(|n| pa.rotation * n).collect();
    let mut shared = false;
    for (j, (pj, hj)) in leaves.iter().enumerate() {
        if j == a || hj.x < 0. {
            continue;
        }
        let Some(nj) = active(hj, &pj.inverse_transform_point(p), tol) else { continue };
        shared = true;
        if nj.is_empty() {
            return Some(None);
        }
        let nj: Vec<Vector3<f32>> = nj.into_iter().map(|n| pj.rotation * n).collect();
        common.retain(|n| nj.iter().any(|m| n.dot(m) > 1. - 1e-6));
    }
    if !shared {
        return None;
    }
    Some((common.len() == 1).then(|| common[0]))
}

fn cuboids(s: &dyn Shape) -> Option<Vec<(Isometry3<f32>, Vector3<f32>)>> {
    s.as_compound().map(|c| c.shapes().iter()
        .map(|(p, s)| (*p, s.as_cuboid().map_or(Vector3::repeat(-1.), |c| c.half_extents))).collect())
}

/// Rebuild single-point seam rows in place, on either side. `rel` = pose of
/// `second` in `first`'s frame (parry's pos12). Returns rows rebuilt.
pub(crate) fn fix<D>(first: &dyn Shape, second: &dyn Shape, rel: &Isometry3<f32>, manifolds: &mut [ContactManifold<(), D>]) -> usize
where D: Copy {
    let (l1, l2) = (cuboids(first), cuboids(second));
    if l1.is_none() && l2.is_none() {
        return 0;
    }
    let pose_of = |s: &dyn Shape, k: u32| s.as_compound().map_or(Isometry3::identity(), |c| c.shapes()[k as usize].0);
    let mut fixed = 0;
    let diag = crate::env_flag!("LEGOPHYS_DIAG_SEAM");
    for m in manifolds.iter_mut() {
        if m.points.is_empty() {
            continue;
        }
        if diag {
            for (side, s, k, pts) in [(2, second, m.subshape2, m.points.iter().map(|p| p.local_p2).collect::<Vec<_>>()), (1, first, m.subshape1, m.points.iter().map(|p| p.local_p1).collect())] {
                let l = if side == 2 { l2.as_ref() } else { l1.as_ref() };
                if let Some(l) = l.filter(|l| l.get(k as usize).is_some_and(|x| x.1.x >= 0.)) {
                    let pos = pose_of(s, k);
                    let r: Vec<_> = pts.iter().map(|p| seam_normal(l, k as usize, &(pos * p))).collect();
                    if r.iter().any(|x| x.is_some()) { eprintln!("SEAMDIAG side {side} leaf {k} npts {} {:?} n1 {:?}", pts.len(), r, m.local_n1.as_slice()); }
                }
            }
        }
        let pos1 = pose_of(first, m.subshape1);
        let pos2 = pose_of(second, m.subshape2);
        // The common seam normal of ALL witnesses on one side (a line contact
        // along the seam has two), else None.
        let common = |l: &[(Isometry3<f32>, Vector3<f32>)], k: usize, pts: &mut dyn Iterator<Item = Point3<f32>>| {
            let mut f0: Option<Vector3<f32>> = None;
            for p in pts {
                let Some(Some(f)) = seam_normal(l, k, &p) else { return None };
                if f0.is_some_and(|g| g.dot(&f) < 1. - 1e-6) { return None; }
                f0 = Some(f);
            }
            f0
        };
        // Body-2 side.
        if let Some(l) = l2.as_ref().filter(|l| l.get(m.subshape2 as usize).is_some_and(|x| x.1.x >= 0.)) {
            if let Some(f) = common(l, m.subshape2 as usize, &mut m.points.iter().map(|pt| pos2 * pt.local_p2)) {
                let n2 = pos2.rotation.inverse() * f;
                if n2.dot(&m.local_n2) <= 1. - 1e-6 {
                    m.local_n2 = n2;
                    m.local_n1 = pos1.rotation.inverse() * (rel.rotation * -f);
                    for q in m.points.iter_mut() {
                        let p1 = rel.inverse() * (pos1 * q.local_p1);
                        let p2 = pos2 * q.local_p2;
                        let dist = (p1 - p2).dot(&f);
                        q.local_p2 = pos2.inverse_transform_point(&(p1 - f * dist));
                        q.dist = dist;
                    }
                    fixed += 1;
                    continue;
                }
            }
        }
        // Body-1 side.
        if let Some(l) = l1.as_ref().filter(|l| l.get(m.subshape1 as usize).is_some_and(|x| x.1.x >= 0.)) {
            if let Some(f) = common(l, m.subshape1 as usize, &mut m.points.iter().map(|pt| pos1 * pt.local_p1)) {
                let n1 = pos1.rotation.inverse() * f;
                if n1.dot(&m.local_n1) <= 1. - 1e-6 {
                    m.local_n1 = n1;
                    m.local_n2 = pos2.rotation.inverse() * (rel.rotation.inverse() * -f);
                    for q in m.points.iter_mut() {
                        let p1 = pos1 * q.local_p1;
                        let p2 = rel * (pos2 * q.local_p2); // body-1 frame
                        let dist = (p2 - p1).dot(&f);
                        q.local_p1 = pos1.inverse_transform_point(&(p2 - f * dist));
                        q.dist = dist;
                    }
                    fixed += 1;
                }
            }
        }
    }
    fixed
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seam_of_flush_boxes_is_the_face_and_real_edges_are_kept() {
        let plate = (Isometry3::translation(0.8, 0.8, -0.8), Vector3::new(7.2, 7.2, 0.8));
        let wall = (Isometry3::translation(0.8, 7.2, -5.6), Vector3::new(7.2, 0.8, 4.0));
        let l = [plate, wall];
        let f = seam_normal(&l, 0, &Point3::new(0., 8., -1.6)).unwrap().unwrap();
        assert!((f - Vector3::y()).norm() < 1e-6);
        assert!(seam_normal(&l, 0, &Point3::new(0., 8., 0.)).is_none());
        assert!(seam_normal(&l, 0, &Point3::new(0., 6.4, -1.6)).unwrap().is_none());
    }

    #[test]
    fn pile_pair_seam_row_is_rebuilt_on_either_side() {
        use rapier3d::parry::query::TrackedContact;
        use rapier3d::parry::shape::{PackedFeatureId, SharedShape};
        let a = SharedShape::compound(vec![
            (Isometry3::translation(0.8, 0.8, -0.8), SharedShape::cuboid(7.2, 7.2, 0.8)),
            (Isometry3::translation(0.8, 7.2, -5.6), SharedShape::cuboid(7.2, 0.8, 4.0)),
        ]);
        let b = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cuboid(2.0, 0.5, 0.3))]);
        let pos_b = Isometry3::translation(0., 8.1, -1.6);           // B in A's frame
        let tilted = Vector3::new(0., 0.955, -0.29).normalize();      // GJK edge normal (A outward)
        let seam_plate_local = Point3::new(-0.8, 7.2, -0.8);         // A body (0, 8, -1.6) on the plate leaf
        let b_local = Point3::new(0., -0.08, 0.);                    // A body (0, 8.02, -1.6)
        // A first.
        let mut m = ContactManifold::<(), crate::V>::with_data(0, 0, ());
        m.subshape_pos1 = Some(Isometry3::translation(0.8, 0.8, -0.8));
        m.subshape_pos2 = Some(Isometry3::identity());
        m.local_n1 = tilted; m.local_n2 = -tilted;
        m.points.push(TrackedContact::new(seam_plate_local, b_local, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, 0.019));
        let mut ms = vec![m];
        assert_eq!(fix(a.as_ref(), b.as_ref(), &pos_b, &mut ms), 1);
        assert!((ms[0].local_n1 - Vector3::y()).norm() < 1e-5, "{:?}", ms[0].local_n1);
        assert!((ms[0].points[0].dist - 0.02).abs() < 1e-5, "{}", ms[0].points[0].dist);
        // A second.
        let mut m = ContactManifold::<(), crate::V>::with_data(0, 0, ());
        m.subshape_pos1 = Some(Isometry3::identity());
        m.subshape_pos2 = Some(Isometry3::translation(0.8, 0.8, -0.8));
        m.local_n1 = -tilted; m.local_n2 = tilted;
        m.points.push(TrackedContact::new(b_local, seam_plate_local, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, 0.019));
        let mut ms = vec![m];
        assert_eq!(fix(b.as_ref(), a.as_ref(), &pos_b.inverse(), &mut ms), 1);
        assert!((ms[0].local_n2 - Vector3::y()).norm() < 1e-5, "{:?}", ms[0].local_n2);
        assert!((ms[0].points[0].dist - 0.02).abs() < 1e-5, "{}", ms[0].points[0].dist);
        // A real convex edge (top outer edge, only the plate) is left to parry.
        let mut m = ContactManifold::<(), crate::V>::with_data(0, 0, ());
        m.subshape_pos1 = Some(Isometry3::translation(0.8, 0.8, -0.8));
        m.local_n1 = tilted; m.local_n2 = -tilted;
        m.points.push(TrackedContact::new(Point3::new(-0.8, 7.2, 0.8), b_local, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, 0.019));
        let mut ms = vec![m];
        assert_eq!(fix(a.as_ref(), b.as_ref(), &pos_b, &mut ms), 0);
    }
}
