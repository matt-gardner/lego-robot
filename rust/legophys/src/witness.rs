//! Catalog contact witness dedupe (0.6.5). parry's support-map generator can
//! append an extra GJK witness that coincides with a feature-clipped witness.
//! In f32 its gap flickers (e.g. 1.1 <-> 11.6 um) across the 5 um row band, so
//! the row set changes per step and redistributes load, ratcheting velocity.
//! Coincident witnesses inside one manifold (local_p1 within TOLERANCE, scene
//! mm) are physically one support point: keep only the deepest.
use super::V;
use rapier3d::parry::query::ContactManifold;

/// 10 um in scene millimetres.
pub(crate) const TOLERANCE: f32 = 0.01;

pub(crate) fn dedupe(manifolds: &mut [ContactManifold<(), V>]) {
    for m in manifolds {
        if m.points.len() < 2 {
            continue;
        }
        let mut keep = vec![true; m.points.len()];
        for i in 0..m.points.len() {
            for j in i + 1..m.points.len() {
                if !keep[i] || !keep[j] {
                    continue;
                }
                let (p, q) = (&m.points[i], &m.points[j]);
                if (p.local_p1 - q.local_p1).norm() < TOLERANCE {
                    // Deepest survives; ties keep the earlier (stable) witness.
                    if q.dist < p.dist { keep[i] = false } else { keep[j] = false }
                }
            }
        }
        let mut k = keep.iter();
        m.points.retain(|_| *k.next().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::Point3;
    use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
    fn point(y: f32, dist: f32) -> TrackedContact<V> {
        TrackedContact::new(Point3::new(0., y, 0.), Point3::new(0., y, 0.), PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, dist)
    }
    #[test]
    fn coincident_witnesses_collapse_to_the_deepest_and_distinct_ones_stay() {
        let mut m = vec![ContactManifold::<(), V>::new()];
        // The flicker case: end witness at -5 um plus a coincident GJK witness
        // whose gap is either 1.1 um or 11.6 um; the row set must not depend on it.
        for flicker in [0.0011f32, 0.0116] {
            m[0].points = vec![point(0.07, -0.005), point(29.94, -0.005), point(29.94 + 1e-4, flicker)];
            dedupe(&mut m);
            let ys: Vec<_> = m[0].points.iter().map(|p| (p.local_p1.y, p.dist)).collect();
            assert_eq!(ys, vec![(0.07, -0.005), (29.94, -0.005)]);
        }
        // Distinct points 20 um apart are kept.
        m[0].points = vec![point(0., -0.001), point(0.02, -0.002)];
        dedupe(&mut m);
        assert_eq!(m[0].points.len(), 2);
    }
}
