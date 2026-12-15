//! F2b: speculative manifolds for moving catalog pairs carry the closest point
//! only. With spin, a different feature of the same leaf (its leading corner)
//! sweeps toward the partner faster than that witness, so a single speculative
//! row cannot stop it and the corner tunnels in one step (live seeds 14/17).
//!
//! Each polyhedral leaf's vertices are projected EXACTLY onto the partner leaf
//! (parry point projection). A vertex outside the partner with a true gap in
//! (slop, prediction] becomes a speculative witness with its own true normal;
//! witnesses whose normal differs from the manifold's go into an added row.
//! (A tangent-plane extrapolation created ghost rows off the partner's face.)
//! Only all-positive (speculative) manifolds are extended; touching manifolds
//! are never altered. Curved leaves are excluded (rolling parts).
use rapier3d::na::{Isometry3, Point3, Unit, Vector3};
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

/// Touching (penetrating) manifolds between polyhedral leaves carry only the
/// deepest feature's points. A flat leaf resting on a face then has support on
/// one edge only; position correction rotates it about that edge, the far edge
/// sinks, and the next step flips (s14 0904/24246 pair sinks 1.6 mm while
/// chattering at +-5 rad/s). Add each vertex of either leaf that lies within
/// `band` of the manifold's face plane (gap along n1) and whose foot lies on
/// the partner, as an extra row point with the manifold normal.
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
        // face plane of leaf 1 through the deepest witness's leaf-1 point
        let mut found: Vec<(f32, Point3<f32>, Point3<f32>)> = Vec::new();
        for v2 in vertices(l2) {
            let v1 = pos12 * v2;
            let gap = n1.dot(&(v1 - p_ref));
            if gap > band || gap < d_ref - 1e-4 {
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
            if gap > band || gap < d_ref - 1e-4 {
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

pub(crate) fn extend<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut Vec<ContactManifold<(), D>>,
) {
    let mut rows = Vec::new();
    for m in manifolds.iter_mut() {
        if m.points.is_empty() || m.points.iter().any(|p| p.dist <= 0.005) {
            continue;
        }
        let Some(n1) = m.local_n1.try_normalize(1e-6) else { continue };
        let Some(l1) = crate::collision::leaf(first, m.subshape1) else { continue };
        let Some(l2) = crate::collision::leaf(second, m.subshape2) else { continue };
        if l1.as_cylinder().is_some() || l2.as_cylinder().is_some() {
            continue;
        }
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        // (gap, point on leaf 1, point on leaf 2, normal leaf1->leaf2 in leaf-1 frame)
        let mut found: Vec<(f32, Point3<f32>, Point3<f32>, Vector3<f32>)> = Vec::new();
        for v2 in vertices(l2) {
            let v1 = pos12 * v2;
            let proj = l1.project_local_point(&v1, true);
            if proj.is_inside {
                continue;
            }
            let d = v1 - proj.point;
            let gap = d.norm();
            if gap > 0.005 && gap <= prediction {
                found.push((gap, proj.point, v2, d / gap));
            }
        }
        for u1 in vertices(l1) {
            let u2 = pos12.inverse_transform_point(&u1);
            let proj = l2.project_local_point(&u2, true);
            if proj.is_inside {
                continue;
            }
            let d = pos12.transform_vector(&(proj.point - u2));
            let gap = d.norm();
            if gap > 0.005 && gap <= prediction {
                found.push((gap, u1, proj.point, d / gap));
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        if std::env::var("LEGOPHYS_DIAG_SWEEP").is_ok() {
            let raw: Vec<_> = vertices(l2).iter().map(|v2| { let v1 = pos12 * v2; let p = l1.project_local_point(&v1, true); (p.is_inside, (v1 - p.point).norm(), n1.dot(&(v1 - p.point))) }).collect();
            eprintln!("SWEEPDBG sub ({},{}) n1 {:?} pred {prediction} found {} raw {:?}", m.subshape1, m.subshape2, n1, found.len(), raw);
        }
        found.truncate(MAX_EXTRA);
        for (gap, q1, q2, n) in found {
            if m.points.iter().any(|p| (p.local_p1 - q1).norm_squared() < 1e-6) {
                continue;
            }
            let mut c = TrackedContact::new(q1, q2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, gap);
            c.data = D::default();
            if n.dot(&n1) > 0.99999 {
                m.points.push(c);
            } else if std::env::var("LEGOPHYS_SWEEP_NOROWS").is_ok() {
            } else if let Some(row) = rows.iter_mut().find(|r: &&mut ContactManifold<(), D>| {
                r.subshape1 == m.subshape1 && r.subshape2 == m.subshape2 && r.local_n1.dot(&n) > 0.99999
            }) {
                row.points.push(c);
            } else {
                let mut row = m.clone();
                row.points.clear();
                row.local_n1 = *Unit::new_normalize(n);
                row.local_n2 = pos12.inverse_transform_vector(&-n);
                row.points.push(c);
                rows.push(row);
            }
        }
    }
    manifolds.extend(rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spinning_plate_gets_exact_leading_corner_rows() {
        // A 16x1.6x16 plate tilted 0.1 rad above a large slab: closest corner
        // 0.3 mm away; the other near-side corners within 2 mm must appear
        // with their exact gap to the slab top (normal +Y).
        let slab = SharedShape::cuboid(50., 5., 50.);
        let plate = SharedShape::cuboid(8., 0.8, 8.);
        let rel = Isometry3::new(Vector3::new(0., 5. + 0.8 + 0.3 + 8. * 0.1f32.sin(), 0.), Vector3::new(0.1, 0., 0.));
        let mut ms: Vec<ContactManifold<(), Vector3<f64>>> = Vec::new();
        use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
        DefaultQueryDispatcher.contact_manifolds(&rel, slab.as_ref(), plate.as_ref(), 2.0, &mut ms, &mut None).unwrap();
        let before: usize = ms.iter().map(|m| m.points.len()).sum();
        extend(&slab, &plate, &rel, 2.0, &mut ms);
        let after: usize = ms.iter().map(|m| m.points.len()).sum();
        assert!(after > before, "{before} {after}");
        for m in &ms {
            for p in &m.points {
                assert!(p.dist > 0.005 && p.dist <= 2.0 + 1e-3, "{}", p.dist);
                // exact: witness on slab top, gap = height of the plate point above it
                let q2 = rel * p.local_p2;
                assert!((q2.y - 5. - p.dist).abs() < 2e-3, "{} vs {}", q2.y - 5., p.dist);
            }
        }
    }
}
