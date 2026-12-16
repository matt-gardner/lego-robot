//! Approach-aware cylinder-rim normal (corner-onto-stud impacts).
//!
//! A polyhedral vertex/edge that strikes a cylinder's sharp rim edge has no
//! unique rigid-body normal: it lies in the cone between the cap normal and
//! the radial wall normal. parry's EPA returns an interpolation from its
//! polytope approximation (3245a corner on 3001 stud 9, 0.45 m drop: 37 deg,
//! 2200 uN*s along it, releasing the part sideways at 0.6-0.9 m/s where the
//! hi-res Rapier-Coulomb oracle releases it at 0.13-0.31 m/s; drop_sweep.py).
//!
//! For such a rim contact the witness on the other leaf is traced back along
//! its velocity relative to the cylinder over the step. The rim region is the
//! intersection of the cap slab |y| <= h and the wall cylinder rho <= r; the
//! constraint the witness satisfied LAST is the feature it crossed to get in,
//! so the contact takes that feature's exact normal: the cap normal for a
//! body arriving from above (as with Rapier's polygonal cap), the radial
//! normal for one arriving from the side. Distances are recomputed exactly
//! along the chosen normal. Contacts not at the rim, or whose witness was
//! already inside one step ago, keep parry's result.
//! LEGOPHYS_NO_RIM_NORMAL disables it.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::query::ContactManifold;
use rapier3d::parry::shape::Shape;

type V = Vector3<f64>;

fn leaf(shape: &dyn Shape, sub: u32) -> &dyn Shape {
    match shape.as_compound() {
        Some(c) => &*c.shapes()[sub as usize].1,
        None => shape,
    }
}

fn polyhedral(s: &dyn Shape) -> bool {
    s.as_cuboid().is_some() || s.as_convex_polyhedron().is_some()
}

/// Which feature a point entering the cylinder from `prev` to `now` (cylinder
/// frame, Y axial) crossed last: Some(true) = cap, Some(false) = wall, None =
/// it was already inside (or did not enter through the rim region).
pub(crate) fn crossed(prev: &Point3<f64>, now: &Point3<f64>, h: f64, r: f64) -> Option<bool> {
    let rho = |p: &Point3<f64>| p.x.hypot(p.z);
    let (yo, yn) = (prev.y.abs(), now.y.abs());
    let (ro, rn) = (rho(prev), rho(now));
    let out_cap = yo > h;
    let out_wall = ro > r;
    match (out_cap, out_wall) {
        (false, false) => None,
        (true, false) => Some(true),
        (false, true) => Some(false),
        (true, true) => {
            let t_cap = (yo - h) / (yo - yn).max(1e-12);
            let t_wall = (ro - r) / (ro - rn).max(1e-12);
            Some(t_cap >= t_wall)
        }
    }
}

/// `pose1`: world pose of body 1; `vel`: world velocity of a material point
/// of body 2 relative to body 1 at a world point.
pub(crate) fn repair<D: Copy>(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    pose1: &Isometry3<f64>,
    vel: impl Fn(&Point3<f64>) -> V,
    dt: f64,
    manifolds: &mut [ContactManifold<(), D>],
) {
    for m in manifolds.iter_mut() {
        if m.points.is_empty() {
            continue;
        }
        let (l1, l2) = (leaf(first, m.subshape1), leaf(second, m.subshape2));
        // Cylinder on side 1 (flip = false) or side 2.
        let (cyl, flip) = match (l1.as_cylinder(), l2.as_cylinder()) {
            (Some(c), None) if polyhedral(l2) => (*c, false),
            (None, Some(c)) if polyhedral(l1) => (*c, true),
            _ => continue,
        };
        let sp1 = m.subshape_pos1.unwrap_or_else(Isometry3::identity);
        let sp2 = m.subshape_pos2.unwrap_or_else(Isometry3::identity);
        let pos12: Isometry3<f64> = sp1.inv_mul(&(relative * sp2)).cast();
        // Cylinder leaf frame <- other leaf frame, and cylinder leaf -> world.
        let (to_cyl, cyl_world): (Isometry3<f64>, Isometry3<f64>) = if flip {
            (pos12.inverse(), pose1 * relative.cast::<f64>() * sp2.cast::<f64>())
        } else {
            (pos12, pose1 * sp1.cast::<f64>())
        };
        // Normal out of the cylinder towards the other leaf, cylinder frame.
        let n_c: V = if flip { -(pos12.inverse_transform_vector(&m.local_n1.cast::<f64>())) } else { m.local_n1.cast() };
        let Some(n_c) = n_c.try_normalize(1e-9) else { continue };
        let (h, r) = (cyl.half_height as f64, cyl.radius as f64);
        // Rim contacts only: normal strictly inside the cap/wall cone.
        if n_c.y.abs() < 0.05 || n_c.y.abs() > 0.995 {
            continue;
        }
        // Deepest point decides; its witness on the other leaf, cylinder frame.
        let Some(k) = (0..m.points.len()).min_by(|&i, &j| m.points[i].dist.total_cmp(&m.points[j].dist)) else { continue };
        let other_pt = |p: &rapier3d::parry::query::TrackedContact<D>| -> Point3<f64> {
            to_cyl * if flip { p.local_p1.cast::<f64>() } else { p.local_p2.cast::<f64>() }
        };
        let cyl_pt = |p: &rapier3d::parry::query::TrackedContact<D>| -> Point3<f64> {
            if flip { p.local_p2.cast() } else { p.local_p1.cast() }
        };
        let w = cyl_pt(&m.points[k]);
        if (w.y.abs() - h).abs() > 0.02 * h.max(0.05) || (w.x.hypot(w.z) - r).abs() > 0.02 * r {
            continue;
        }
        let q = other_pt(&m.points[k]);
        // Relative velocity of the other leaf's material point, cylinder frame.
        let qw = cyl_world * q;
        let u = cyl_world.inverse_transform_vector(&vel(&qw));
        let prev = q - u * dt;
        let Some(cap) = crossed(&prev, &q, h, r) else { continue };
        let sign = if w.y >= 0. { 1. } else { -1. };
        let mut new_n = V::zeros();
        for p in m.points.iter_mut() {
            let q = other_pt(p);
            let (n, on_cyl, dist) = if cap {
                let rho = q.x.hypot(q.z);
                let s = if rho > r { r / rho } else { 1. };
                (V::new(0., sign, 0.), Point3::new(q.x * s, sign * h, q.z * s), sign * q.y - h)
            } else {
                let rho = q.x.hypot(q.z).max(1e-12);
                let d = V::new(q.x / rho, 0., q.z / rho);
                (d, Point3::new(d.x * r, q.y.clamp(-h, h), d.z * r), rho - r)
            };
            new_n = n;
            if flip {
                // Leaf 1 is the polyhedron, leaf 2 the cylinder.
                p.local_p2 = on_cyl.cast();
            } else {
                p.local_p1 = on_cyl.cast();
            }
            p.dist = dist as f32;
        }
        if flip {
            let n1 = -(pos12 * new_n);
            m.local_n1 = n1.cast();
            m.local_n2 = new_n.cast();
        } else {
            m.local_n1 = new_n.cast();
            m.local_n2 = pos12.inverse_transform_vector(&-new_n).cast();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rim_entry_feature_is_the_last_crossed_constraint() {
        let (h, r) = (0.8, 2.4);
        // Falling straight down just inside the rim radius: entered via the cap.
        assert_eq!(crossed(&Point3::new(2.39, 6.0, 0.), &Point3::new(2.39, 0.79, 0.), h, r), Some(true));
        // Arriving sideways just below the cap plane: entered via the wall.
        assert_eq!(crossed(&Point3::new(5.0, 0.79, 0.), &Point3::new(2.39, 0.79, 0.), h, r), Some(false));
        // Diagonal from outside both, crossing the wall first then the cap.
        assert_eq!(crossed(&Point3::new(2.5, 6.0, 0.), &Point3::new(2.39, 0.79, 0.), h, r), Some(true));
        // Already inside: unchanged.
        assert_eq!(crossed(&Point3::new(2.0, 0.5, 0.), &Point3::new(2.1, 0.4, 0.), h, r), None);
    }

    /// Exact 3245a-on-3001 state one tick before the tilted rim row (drop_trace.py,
    /// 0.45 m corner-first, dx 4 mm, 58f9539, tick 147; mm, mm/s). Stud 9 of
    /// 3001 (r 2.4, half 0.8, axis +Z at (4,4,0.8)) vs 3245a leaf 0 (box 8 x
    /// 0.8 x 9.6 at (0,-3.2,-9.6)). parry's rim normal is ~37 deg off the
    /// cap; the corner arrives from above at 2.7 m/s, so the repaired contact
    /// must take the cap normal with the exact cap depth.
    #[test]
    fn falling_3245a_corner_on_stud_rim_takes_the_cap_normal() {
        use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
        use rapier3d::parry::shape::SharedShape;
        use rapier3d::na::{Quaternion, Translation3, UnitQuaternion};
        let up = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::FRAC_PI_2);
        let brick = SharedShape::compound(vec![(Isometry3::from_parts(Translation3::new(4., 4., 0.8), up), SharedShape::cylinder(0.8, 2.4))]);
        let part = SharedShape::compound(vec![(Isometry3::translation(0., -3.2, -9.6), SharedShape::cuboid(8., 0.8, 9.6))]);
        let p1 = Isometry3::<f64>::translation(0., 0., 6.6026428817);
        let p2 = Isometry3::from_parts(
            Translation3::new(3.9864646554, -0.032026022896, 22.278287867),
            UnitQuaternion::from_quaternion(Quaternion::new(0.87706507721, 0.37380850007, 0.28064153658, -0.11074467732)),
        );
        let (v2, w2) = (V::new(-48.796750396, 124.06624312, -2697.6872376), V::new(43.195698909, -5.1400596622, 7.6019717116));
        // Rows of tick 148 are generated from the pose at the end of tick 147.
        let dt = 0.002;
        let p2n = p2;
        let rel: Isometry3<f32> = p1.inv_mul(&p2n).cast();
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&rel, &*brick, &*part, 0.02, &mut ms, &mut None).unwrap();
        let m0 = ms.iter().position(|m| !m.points.is_empty()).expect("rim contact");
        let before = ms[m0].local_n1;
        let c2n = p2n * Point3::new(0., 0., -8.740667826);
        repair(&*brick, &*part, &rel, &p1, |x| v2 + w2.cross(&(x - c2n)), dt, &mut ms);
        let n = ms[m0].local_n1;
        let ax = before.y.abs(); // stud leaf frame: Y axial
        if ax > 0.05 && ax < 0.995 {
            assert!((n - Vector3::y()).norm() < 1e-5, "normal {n:?} (parry {before:?})");
            for p in &ms[m0].points {
                let q = (ms[m0].subshape_pos1.unwrap().inv_mul(&(rel * ms[m0].subshape_pos2.unwrap()))) * p.local_p2;
                assert!((p.dist - (q.y - 0.8)).abs() < 1e-4, "dist {} vs cap {}", p.dist, q.y - 0.8);
            }
        } else {
            panic!("precondition: parry rim normal not tilted: {before:?}");
        }
    }

    /// Feature-normal contact (cap face, not the rim cone): untouched.
    #[test]
    fn cap_face_contact_is_left_to_parry() {
        use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
        use rapier3d::parry::shape::SharedShape;
        use rapier3d::na::{Translation3, UnitQuaternion};
        let stud = SharedShape::cylinder(0.8, 2.4);
        let cube = SharedShape::cuboid(2., 2., 2.);
        // Cube corner (-2,-2,-2) down, placed at rim point (radial 2.391, y = 0.788).
        let rot = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.6) * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 0.5);
        let corner = rot * Vector3::new(-2f32, -2., -2.);
        let lowest = [-1f32, 1.].iter().flat_map(|&a| [-1f32, 1.].iter().flat_map(move |&b| [-1f32, 1.].iter().map(move |&c| rot * Vector3::new(2. * a, 2. * b, 2. * c))))
            .min_by(|p, q| p.y.total_cmp(&q.y)).unwrap();
        let _ = corner;
        let target = Vector3::new(2.391f32, 0.788, 0.);
        let pose = Isometry3::from_parts(Translation3::from(target - lowest), rot);
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&pose, &*stud, &*cube, 0.02, &mut ms, &mut None).unwrap();
        assert!(!ms.is_empty() && !ms[0].points.is_empty());
        let before = ms[0].local_n1;
        // Falling at 3 m/s = 3000 mm/s along -y; stud at rest; dt 2 ms.
        repair(&*stud, &*cube, &pose, &Isometry3::identity(), |_| V::new(0., -3000., 0.), 0.002, &mut ms);
        let n = ms[0].local_n1;
        // parry resolves this one to the cap normal itself: repair is a no-op.
        assert!(before.y.abs() > 0.995, "parry {before:?}");
        assert_eq!(n, before);
    }
}
