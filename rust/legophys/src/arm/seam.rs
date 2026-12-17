//! Arm-vs-body rows on an internal seam of a compound body.
//!
//! A 3003's top plate (leaf 2, z -1.6..0) and its side wall (leaf 3,
//! z -9.6..-1.6) are flush on the outer face y = 8. A jaw face near that seam
//! gets a GJK witness on leaf 2's bottom EDGE with an edge normal tilted 17 deg
//! out of the face (stack_place_3003_on_3003_press tick 7453: n_z 0.29),
//! although the union is a flat face there: the jaw pushes the brick up.
//!
//! Exact law: at a body witness that also lies on the closed boundary of
//! another cuboid leaf of the same body, the union's outward normal cone is
//! within the intersection of both leaves' active-face normal cones (box
//! faces at the point). If exactly one face normal is common, it IS the
//! union's face normal: the row is rebuilt with it and the gap measured
//! along it. If none is common the witness is not on the union's outer
//! surface (a concave crease or interior); the row is kept as parry's (no
//! guess). Cuboid leaves only; tolerance face_normal::INSIDE.
//! Off: LEGOPHYS_NO_ARM_SEAM_NORMAL=1.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::query::ContactManifold;
use rapier3d::parry::shape::Shape;

pub(crate) fn enabled() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !crate::env_flag!("LEGOPHYS_NO_ARM_SEAM_NORMAL"))
}

/// Outward unit normals of the cuboid faces (half extents `he`) the point
/// lies on, in the cuboid frame; empty if `p` is outside the closed box.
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
/// on leaf `a`, given the other cuboid leaves of the compound; None when no
/// other leaf contains the point or the common set is not one normal.
pub(crate) fn seam_normal(leaves: &[(Isometry3<f32>, Vector3<f32>)], a: usize, p: &Point3<f32>) -> Option<Option<Vector3<f32>>> {
    let tol = crate::face_normal::INSIDE;
    let (pa, ha) = &leaves[a];
    let na: Vec<Vector3<f32>> = active(ha, &pa.inverse_transform_point(p), tol)?.into_iter().map(|n| pa.rotation * n).collect();
    let mut common = na;
    let mut shared = false;
    for (j, (pj, hj)) in leaves.iter().enumerate() {
        if j == a {
            continue;
        }
        let Some(nj) = active(hj, &pj.inverse_transform_point(p), tol) else { continue };
        shared = true;
        let nj: Vec<Vector3<f32>> = nj.into_iter().map(|n| pj.rotation * n).collect();
        if nj.is_empty() {
            return Some(None); // interior of another leaf: not on the union surface
        }
        common.retain(|n| nj.iter().any(|m| n.dot(m) > 1. - 1e-6));
    }
    if !shared {
        return None;
    }
    Some((common.len() == 1).then(|| common[0]))
}

/// Rebuild seam rows in place. `rel` = body pose in the link frame.
pub(crate) fn fix(link: &dyn Shape, body: &dyn Shape, rel: &Isometry3<f32>, manifolds: &mut [ContactManifold<(), crate::V>]) {
    let (Some(lc), Some(bc)) = (link.as_compound(), body.as_compound()) else { return };
    let leaves: Vec<(Isometry3<f32>, Vector3<f32>)> = bc.shapes().iter()
        .map(|(p, s)| (*p, s.as_cuboid().map_or(Vector3::repeat(-1.), |c| c.half_extents))).collect();
    for m in manifolds.iter_mut() {
        let a = m.subshape2 as usize;
        if m.points.len() != 1 || leaves.get(a).is_none_or(|l| l.1.x < 0.) {
            continue;
        }
        let pos1 = lc.shapes()[m.subshape1 as usize].0;
        let pos2 = leaves[a].0;
        let pt = &m.points[0];
        let p2 = pos2 * pt.local_p2; // body frame
        let Some(Some(f)) = seam_normal(&leaves, a, &p2) else { continue };
        let p1 = rel.inverse() * (pos1 * pt.local_p1); // body frame
        let n2 = pos2.rotation.inverse() * f;
        if n2.dot(&m.local_n2) > 1. - 1e-6 {
            continue; // already the face normal
        }
        let dist = (p1 - p2).dot(&f);
        let foot = p1 - f * dist; // on the face plane
        m.local_n2 = n2;
        m.local_n1 = pos1.rotation.inverse() * (rel.rotation * -f);
        let q = &mut m.points[0];
        q.local_p2 = pos2.inverse_transform_point(&foot);
        q.dist = dist;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seam_of_flush_boxes_is_the_face_and_real_edges_are_kept() {
        // 3003-like: plate z -1.6..0 and wall z -9.6..-1.6, flush at y = 8.
        let plate = (Isometry3::translation(0.8, 0.8, -0.8), Vector3::new(7.2, 7.2, 0.8));
        let wall = (Isometry3::translation(0.8, 7.2, -5.6), Vector3::new(7.2, 0.8, 4.0));
        let l = [plate, wall];
        // Seam point on the outer face: union normal +y only.
        let f = seam_normal(&l, 0, &Point3::new(0., 8., -1.6)).unwrap().unwrap();
        assert!((f - Vector3::y()).norm() < 1e-6);
        // Real convex outer edge of the plate (top): no other leaf there.
        assert!(seam_normal(&l, 0, &Point3::new(0., 8., 0.)).is_none());
        // Interior seam (inside face of the wall meets the plate underside): crease, no single normal.
        assert!(seam_normal(&l, 0, &Point3::new(0., 6.4, -1.6)).unwrap().is_none());
    }
}
