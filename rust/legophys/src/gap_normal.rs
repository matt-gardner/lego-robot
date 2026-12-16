//! Separating-axis repair of parry's polyhedral contact normal below f32
//! resolution (incline_slide_gap_sweep).
//!
//! parry's pfm-pfm manifold takes its normal from the GJK closest-points
//! direction. When the true distance is below the f32 resolution of the leaf
//! coordinates (a cube 4.9-6.9 nm off a hull slab whose vertices sit ~100 mm
//! from the leaf origin; ulp ~7.6e-6 mm), GJK terminates with p1 ~ p2 and an
//! arbitrary direction: (0, -0.124, 0.992) for a 35 deg slope whose face
//! normal is (-0.574, 0, 0.819). Rows along that direction hold the cube
//! with ~zero normal travel, friction is applied about the wrong cone and
//! the cube never even falls (all five nm starts frozen; 0 and 1 nm, which
//! take the penetration path, slide).
//!
//! For a leaf pair that is polyhedral on both sides (cuboid / convex hull)
//! whose parry manifold reports |dist| within that resolution, the
//! separation along parry's normal is compared, in f64, with the separation
//! along every face normal of both leaves. A valid contact normal is a
//! maximum-separation axis; if a face axis separates the leaves by more than
//! the coordinate resolution beyond parry's normal, the manifold is rebuilt
//! along that face axis with parry's own polygonal-feature clipping (full
//! hull faces are restored afterwards by face_clip::refine). Pairs where
//! parry's normal is already a maximum-separation axis are untouched.
use rapier3d::na::{Isometry3, Point3, Unit, Vector3};
use rapier3d::parry::query::ContactManifold;
use rapier3d::parry::shape::{PolygonalFeature, PolygonalFeatureMap, Shape};

type V = Vector3<f64>;

fn leaf(shape: &dyn Shape, sub: u32) -> &dyn Shape {
    match shape.as_compound() {
        Some(c) => &*c.shapes()[sub as usize].1,
        None => shape,
    }
}

/// Vertices and outward face normals (leaf frame) of a polyhedral leaf.
fn polyhedron(shape: &dyn Shape) -> Option<(Vec<Point3<f32>>, Vec<Vector3<f32>>)> {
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
        let n = (0..3)
            .flat_map(|i| [1f32, -1.].map(|s| { let mut e = Vector3::zeros(); e[i] = s; e }))
            .collect();
        Some((v, n))
    } else if let Some(p) = shape.as_convex_polyhedron() {
        Some((p.points().to_vec(), p.faces().iter().map(|f| *f.normal).collect()))
    } else {
        None
    }
}

/// Signed separation of leaf 2 from leaf 1 along `n` (leaf-1 frame, f64).
fn separation(v1: &[V], v2: &[V], n: &V) -> f64 {
    let h1 = v1.iter().map(|p| p.dot(n)).fold(f64::NEG_INFINITY, f64::max);
    let l2 = v2.iter().map(|p| p.dot(n)).fold(f64::INFINITY, f64::min);
    l2 - h1
}

fn support_feature(shape: &dyn Shape, dir: &Unit<Vector3<f32>>, out: &mut PolygonalFeature) -> bool {
    if let Some(c) = shape.as_cuboid() {
        c.local_support_feature(dir, out);
    } else if let Some(p) = shape.as_convex_polyhedron() {
        p.local_support_feature(dir, out);
    } else {
        return false;
    }
    true
}

pub(crate) fn repair<D: Copy + Default>(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut [ContactManifold<(), D>],
) {
    for m in manifolds.iter_mut() {
        // Empty leaf manifold: GJK reported no contact within the prediction
        // distance. Below ~10 um at ~100 mm coordinates that is also a
        // precision failure (cube 0.1, 1 and 10 um off the slab: empty, while
        // 3 and 19 um give the face rows), and the speculative row the
        // prediction band exists for is missing: the body free-falls a tick
        // and lands in penetration. Checked the same way below; only real
        // clipped witness pairs within the prediction distance are kept.
        let dist = m.points.iter().map(|p| p.dist).reduce(f32::min);
        let (s1, s2) = (leaf(first, m.subshape1), leaf(second, m.subshape2));
        let (Some((p1, n1s)), Some((p2, n2s))) = (polyhedron(s1), polyhedron(s2)) else { continue };
        let pos1 = m.subshape_pos1.unwrap_or_else(Isometry3::identity);
        let pos2 = m.subshape_pos2.unwrap_or_else(Isometry3::identity);
        let pos12 = pos1.inv_mul(&(relative * pos2));
        let pos12d: Isometry3<f64> = pos12.cast();
        let v1: Vec<V> = p1.iter().map(|p| p.coords.cast()).collect();
        let v2: Vec<V> = p2.iter().map(|p| (pos12d * p.cast::<f64>()).coords).collect();
        // f32 resolution of these leaf coordinates (4 ulp of the largest).
        let scale = v1.iter().chain(&v2).map(|p| p.amax()).fold(0., f64::max);
        let resolution = 4. * f32::EPSILON as f64 * scale.max(1.);
        match dist {
            Some(d) if (d as f64).abs() > resolution => continue,
            _ => {}
        }
        let parry_n: V = m.local_n1.cast();
        let parry_sep = match (dist, parry_n.try_normalize(1e-9)) {
            (Some(_), Some(n)) => separation(&v1, &v2, &n),
            (Some(_), None) => continue,
            (None, _) => f64::NEG_INFINITY,
        };
        let axes = n1s
            .iter()
            .map(|n| n.cast::<f64>())
            .chain(n2s.iter().map(|n| -(pos12d * n.cast::<f64>())));
        let Some((best, best_sep)) = axes
            .filter_map(|n| n.try_normalize(1e-9))
            .map(|n| (n, separation(&v1, &v2, &n)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };
        if best_sep <= parry_sep + resolution || best_sep > prediction as f64 {
            continue;
        }
        let n1 = Unit::new_normalize(best.cast::<f32>());
        let n2 = Unit::new_normalize(pos12.inverse_transform_vector(&-*n1));
        let (mut f1, mut f2) = (PolygonalFeature::default(), PolygonalFeature::default());
        if !(support_feature(s1, &n1, &mut f1) && support_feature(s2, &n2, &mut f2)) {
            continue;
        }
        let old = m.points.clone();
        m.points.clear();
        PolygonalFeature::contacts(&pos12, &pos12.inverse(), &n1, &n2, &f1, &f2, m, false);
        m.points.retain(|p| p.dist <= prediction);
        if m.points.is_empty() {
            m.points = old;
            continue;
        }
        m.local_n1 = *n1;
        m.local_n2 = *n2;
        m.match_contacts(&old);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rapier3d::na::Translation3;
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
    use rapier3d::parry::shape::SharedShape;

    /// incline_slide_gap_sweep geometry (mm): 4 mm half-extent cube on a
    /// 35 deg hull slab, `gap_mm` off the face along its normal.
    pub(crate) fn incline(gap_mm: f64) -> (SharedShape, SharedShape, Isometry3<f64>, V) {
        let th = 35f64.to_radians();
        let d = V::new(th.cos(), 0., th.sin());
        let n = V::new(-th.sin(), 0., th.cos());
        let o = V::new(-100., 0., 8.);
        let mut v = Vec::new();
        for a in [o, o + 240. * d, o - 6. * n, o + 240. * d - 6. * n] {
            for y in [-20., 20.] {
                let p = a + V::new(0., y, 0.);
                v.push(Point3::new(p.x as f32, p.y as f32, p.z as f32));
            }
        }
        let slab = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::convex_hull(&v).unwrap())]);
        let cube = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cuboid(4., 4., 4.))]);
        let c = o + 200. * d + (4. + gap_mm) * n;
        let pose = Isometry3::from_parts(
            Translation3::new(c.x, c.y, c.z),
            rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -th),
        );
        (slab, cube, pose, n)
    }

    fn manifolds(gap_mm: f64, repaired: bool) -> (Vec<ContactManifold<(), ()>>, V) {
        let (slab, cube, pose, n) = incline(gap_mm);
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        let rel = pose.cast();
        DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cube, 0.02, &mut ms, &mut None).unwrap();
        if repaired {
            repair(&*slab, &*cube, &rel, 0.02, &mut ms);
        }
        (ms, n)
    }

    #[test]
    fn speculative_gap_within_prediction_gets_face_rows() {
        for g in [1e-4, 1e-3, 1e-2] {
            // Reproduction: parry leaves the leaf manifold empty.
            let (raw, _) = manifolds(g, false);
            assert!(raw.iter().all(|m| m.points.is_empty()), "gap {g}: parry already has rows");
            let (ms, n) = manifolds(g, true);
            let pts: Vec<_> = ms.iter().flat_map(|m| m.points.iter().map(move |p| (m.local_n1, p.dist))).collect();
            assert!(pts.len() >= 4, "gap {g}: {} rows", pts.len());
            for (n1, d) in pts {
                assert!(n1.cast::<f64>().dot(&n) > 1. - 1e-6, "gap {g}: normal {n1:?}");
                assert!((d as f64 - g).abs() < 2e-5, "gap {g}: dist {d}");
            }
        }
        // Beyond the prediction distance: still no rows.
        let (ms, _) = manifolds(0.05, true);
        assert!(ms.iter().all(|m| m.points.is_empty()));
    }

    #[test]
    fn sub_resolution_gap_keeps_slab_face_normal() {
        for g in [4.9e-6, 5.4e-6, 5.9e-6, 6.4e-6, 6.85e-6] {
            // Reproduction: parry's GJK direction is not the face normal.
            let (raw, n) = manifolds(g, false);
            assert!(raw.iter().any(|m| m.local_n1.cast::<f64>().dot(&n) < 0.99), "gap {g}: parry already correct");
            let (ms, n) = manifolds(g, true);
            assert!(!ms.is_empty() && ms.iter().all(|m| !m.points.is_empty()));
            for m in &ms {
                assert!(m.local_n1.cast::<f64>().dot(&n) > 1. - 1e-6, "gap {g}: normal {:?}", m.local_n1);
                assert!(m.points.len() >= 4, "gap {g}: {} points", m.points.len());
                for p in &m.points {
                    assert!(p.dist.abs() < 1e-4, "gap {g}: dist {}", p.dist);
                }
            }
        }
        // Resolved distances / penetration: parry's output is left as is.
        for g in [0., 1e-6, -1e-3] {
            let (raw, _) = manifolds(g, false);
            let (ms, _) = manifolds(g, true);
            assert_eq!(raw.len(), ms.len());
            for (a, b) in raw.iter().zip(&ms) {
                assert_eq!(a.local_n1, b.local_n1);
                assert_eq!(a.points.len(), b.points.len());
            }
        }
    }
}
