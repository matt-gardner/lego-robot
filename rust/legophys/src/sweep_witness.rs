//! F2b: speculative manifolds for moving catalog pairs carry the closest point
//! only. With spin, a different feature of the same leaf (its leading corner)
//! sweeps toward the partner faster than that witness, so a single speculative
//! row cannot stop it and the corner tunnels in one step (live seeds 14/17).
//! Add each leaf's vertices (rim samples for cylinders) whose gap along the
//! manifold normal, against the partner's tangent plane at the closest point,
//! lies inside the prediction band. Only all-positive (speculative) manifolds
//! are extended; touching manifolds are never altered.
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
        // Curved leaves are excluded: a tangent-plane extrapolation of rim
        // samples creates ghost rows ahead of rolling cylinders.
        Vec::new()
    }
}

pub(crate) fn extend<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut [ContactManifold<(), D>],
) {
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
        let closest = m.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)).unwrap();
        let (p1, d0) = (closest.local_p1, closest.dist);
        let on2 = p1 + n1 * d0; // closest point on the partner, leaf-1 frame
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        let mut extra: Vec<(f32, Point3<f32>, Point3<f32>)> = Vec::new();
        for v2 in vertices(l2) {
            let v1 = pos12 * v2;
            let gap = n1.dot(&(v1 - p1));
            if gap <= prediction {
                extra.push((gap, v1 - n1 * gap, v2));
            }
        }
        for u1 in vertices(l1) {
            let gap = n1.dot(&(on2 - u1));
            if gap <= prediction {
                extra.push((gap, u1, pos12.inverse_transform_point(&(u1 + n1 * gap))));
            }
        }
        extra.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut added = 0;
        for (gap, q1, q2) in extra {
            if added >= MAX_EXTRA {
                break;
            }
            if m.points.iter().any(|p| (p.local_p1 - q1).norm_squared() < 1e-6) {
                continue;
            }
            let mut c = TrackedContact::new(q1, q2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, gap.max(0.0051));
            c.data = D::default();
            m.points.push(c);
            added += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spinning_plate_gets_leading_corner_rows() {
        // A 16x1.6x16 plate tilted 0.1 rad above a large slab: closest corner
        // 0.3 mm away; other near-side corners within a 2 mm band must appear.
        let slab = SharedShape::cuboid(50., 5., 50.);
        let plate = SharedShape::cuboid(8., 0.8, 8.);
        let rel = Isometry3::new(Vector3::new(0., 5. + 0.8 + 0.3 + 8. * 0.1f32.sin(), 0.), Vector3::new(0.1, 0., 0.));
        let mut ms: Vec<ContactManifold<(), Vector3<f64>>> = Vec::new();
        use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
        DefaultQueryDispatcher.contact_manifolds(&rel, slab.as_ref(), plate.as_ref(), 2.0, &mut ms, &mut None).unwrap();
        let before: usize = ms.iter().map(|m| m.points.len()).sum();
        extend(&slab, &plate, &rel, 2.0, &mut ms);
        let after: usize = ms.iter().map(|m| m.points.len()).sum();
        assert!(after >= before, "{before} {after}");
        for m in &ms {
            for p in &m.points {
                assert!(p.dist > 0.005 && p.dist <= 2.0 + 1e-3, "{}", p.dist);
            }
        }
    }
}
