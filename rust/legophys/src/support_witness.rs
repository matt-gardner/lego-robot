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
use rapier3d::parry::query::{ContactManifold, TrackedContact};
use rapier3d::parry::shape::{PackedFeatureId, SharedShape};

const MAX_EXTRA: usize = 12;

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

/// Face normal of a box/hull leaf within 3 degrees of `n`, whose face plane
/// contains `p` (1 um), if any.
fn face_normal(shape: &SharedShape, p: &Point3<f32>, n: &Vector3<f32>) -> Option<Vector3<f32>> {
    let candidates: Vec<Vector3<f32>> = if shape.as_cuboid().is_some() {
        vec![Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y(), Vector3::z(), -Vector3::z()]
    } else if let Some(h) = shape.as_convex_polyhedron() {
        h.faces().iter().map(|f| *f.normal).collect()
    } else {
        return None;
    };
    let cos3 = 3f32.to_radians().cos();
    let verts = vertices(shape);
    candidates
        .into_iter()
        .filter(|c| c.dot(n) > cos3 && c.dot(n) < 1. - 1e-7)
        .filter(|c| {
            let top = verts.iter().map(|v| c.dot(&v.coords)).fold(f32::MIN, f32::max);
            (top - c.dot(&p.coords)).abs() < 1e-3
        })
        .max_by(|a, b| a.dot(n).total_cmp(&b.dot(n)))
}

pub(crate) fn support<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut [ContactManifold<(), D>],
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
        if l1.as_cylinder().is_some() || l2.as_cylinder().is_some() {
            continue;
        }
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        // F4e face snap (s123): an edge-edge manifold normal a few degrees off
        // the leaf-1 face the witness lies on puts the face's other support
        // far outside the band, so a plate overhanging a box edge rocked
        // 0.2-0.28 mm deep. Only the support plane is snapped (<3 deg, witness
        // on that face's plane); the manifold normal itself is unchanged.
        let (n1, d_ref) = match face_normal(l1, &p_ref, &n1) {
            Some(nf) => (nf, nf.dot(&(n1 * d_ref))),
            None => (n1, d_ref),
        };
        let mut found: Vec<(f32, Point3<f32>, Point3<f32>)> = Vec::new();
        for v2 in vertices(l2) {
            let v1 = pos12 * v2;
            let gap = n1.dot(&(v1 - p_ref));
            if !gap.is_finite() || gap > band || gap < d_ref - 1e-4 {
                continue;
            }
            let foot = v1 - n1 * gap;
            if (l1.project_local_point(&foot, false).point - foot).norm() > 1e-3 {
                continue;
            }
            found.push((gap, foot, v2));
        }
        let on2 = p_ref + n1 * d_ref;
        for u1 in vertices(l1) {
            let gap = n1.dot(&(on2 - u1));
            if !gap.is_finite() || gap > band || gap < d_ref - 1e-4 {
                continue;
            }
            let q2 = pos12.inverse_transform_point(&(u1 + n1 * gap));
            if (l2.project_local_point(&q2, false).point - q2).norm() > 1e-3 {
                continue;
            }
            found.push((gap, u1, q2));
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found.truncate(MAX_EXTRA);
        for (gap, q1, q2) in found {
            if m.points.iter().any(|p| (p.local_p1 - q1).norm_squared() < 1e-6) {
                continue;
            }
            let mut c = TrackedContact::new(q1, q2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, gap);
            c.data = D::default();
            m.points.push(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::Vector3;
    use rapier3d::parry::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};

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
