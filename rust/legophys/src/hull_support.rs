//! Farthest vertices of large convex hulls, found without looking at every vertex. Same vertex as parry's search over all
//! of them, so the same results to the last bit.
//!
//! The arm's shapes have up to 2,000 vertices, and every step of a distance search asks for the farthest one in some
//! direction. Directions are sorted into cells. For each cell that is asked for, the vertices that can be the farthest in
//! any of its directions are remembered; there are few, and only these are compared.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::{
    math::Real,
    query::{
        details::{
            contact_manifold_pfm_pfm, contact_manifolds_composite_shape_composite_shape, local_point_projection_on_support_map, NonlinearRigidMotion, NormalConstraints,
            ShapeCastOptions,
        },
        gjk::VoronoiSimplex,
        ClosestPoints, Contact, ContactManifold, ContactManifoldsWorkspace, DefaultQueryDispatcher, PersistentQueryDispatcher, QueryDispatcher, ShapeCastHit,
        Unsupported,
    },
    shape::{ConvexPolyhedron, PolygonalFeature, PolygonalFeatureMap, Shape, ShapeType, SupportMap},
};
use rapier3d::na::Unit;
use std::{cell::RefCell, collections::HashMap, rc::Rc};

/// Smaller hulls are searched whole.
const LARGE: usize = 48;
/// Cells per unit length on the faces of a cube around the origin.
const CELLS: f32 = 32.;

/// A hull whose farthest vertices are found by cells. It stands at the hull's own address: some results are remembered by
/// that.
#[repr(transparent)]
pub(crate) struct Fast(ConvexPolyhedron);

impl Fast {
    /// The hull, if it is large enough to gain.
    pub fn of(hull: &ConvexPolyhedron) -> Option<&Fast> {
        // SAFETY: `Fast` is a transparent wrapper of the same type, so a reference to one is a reference to the other.
        (hull.points().len() >= LARGE).then(|| unsafe { &*(hull as *const ConvexPolyhedron as *const Fast) })
    }

    /// `PointQuery::project_local_point`, as it is for convex hulls.
    pub fn project_local_point(&self, point: &Point3<f32>, solid: bool) -> rapier3d::parry::query::PointProjection {
        local_point_projection_on_support_map(self, &mut VoronoiSimplex::new(), point, solid)
    }
}

/// `Shape::as_support_map`, with cells for large hulls.
pub(crate) fn support_map(shape: &dyn Shape) -> Option<&dyn SupportMap> {
    match shape.as_convex_polyhedron().and_then(Fast::of) {
        Some(fast) => Some(fast),
        None => shape.as_support_map(),
    }
}

type Cell = [i8; 4];

thread_local! {
    /// By vertex buffer: per cell, the vertices to compare, in the hull's order.
    static FARTHEST: RefCell<crate::face_normal::ByAddress<(usize, usize), HashMap<Cell, Rc<Vec<Point3<f32>>>, Quick>>> = RefCell::default();
}

/// Cells are few and need no strong hash.
#[derive(Default, Clone)]
struct Quick(u64);
impl std::hash::BuildHasher for Quick {
    type Hasher = Quick;
    fn build_hasher(&self) -> Quick {
        Quick(0)
    }
}
impl std::hash::Hasher for Quick {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(*b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
}

/// Vertices that can be the farthest in a direction within half a cell of `middle`, in the hull's order.
fn candidates(points: &[Point3<f32>], middle: &Vector3<f64>) -> Vec<Point3<f32>> {
    let height = |p: &Point3<f32>| middle.dot(&p.coords.cast::<f64>());
    let top = points.iter().max_by(|a, b| height(a).total_cmp(&height(b))).unwrap();
    let size = points.iter().map(|p| p.coords.norm()).fold(0f32, f32::max);
    // A direction differs from the middle by half a cell along two axes; the rest is for rounding in single precision.
    let turn = f64::from(0.5 / CELLS) * std::f64::consts::SQRT_2 * 1.01;
    let slack = 1e-5 * f64::from(size) + 1e-6;
    points.iter().filter(|p| height(top) - height(p) <= turn * f64::from((*p - top).norm()) + slack).copied().collect()
}

impl SupportMap for Fast {
    fn local_support_point(&self, dir: &Vector3<Real>) -> Point3<Real> {
        let points = self.0.points();
        let axis = dir.iamax();
        let size = dir[axis].abs();
        if !(size > 0. && size.is_finite()) {
            return self.0.local_support_point(dir);
        }
        let mut cell: Cell = [0, 0, 0, axis as i8];
        for k in 0..3 {
            cell[k] = (dir[k] / size * CELLS).round() as i8;
        }
        let key = (points.as_ptr() as usize, points.len());
        FARTHEST.with(|known| {
            let mut known = known.borrow_mut();
            if known.get(&key).is_none() {
                known.insert(key, HashMap::default());
            }
            let cells = known.get_mut(&key).expect("just put there");
            if cells.len() > 8192 {
                cells.clear();
            }
            let some = cells.entry(cell).or_insert_with(|| {
                let middle = Vector3::from_fn(|k, _| f64::from(cell[k]) / f64::from(CELLS));
                Rc::new(candidates(points, &middle))
            });
            // The first of the farthest, as `point_cloud_support_point` takes it.
            let mut best = some[0];
            let mut height = best.coords.dot(dir);
            for p in &some[1..] {
                let h = p.coords.dot(dir);
                if h > height {
                    (best, height) = (*p, h);
                }
            }
            best
        })
    }
}

impl PolygonalFeatureMap for Fast {
    fn local_support_feature(&self, dir: &Unit<Vector3<Real>>, out: &mut PolygonalFeature) {
        self.0.local_support_feature(dir, out);
    }
    fn is_convex_polyhedron(&self) -> bool {
        true
    }
}

/// parry's dispatcher, with cells for large hulls.
pub(crate) struct Dispatcher;

impl QueryDispatcher for Dispatcher {
    fn intersection_test(&self, pos12: &Isometry3<Real>, g1: &dyn Shape, g2: &dyn Shape) -> Result<bool, Unsupported> {
        DefaultQueryDispatcher.intersection_test(pos12, g1, g2)
    }
    fn distance(&self, pos12: &Isometry3<Real>, g1: &dyn Shape, g2: &dyn Shape) -> Result<Real, Unsupported> {
        DefaultQueryDispatcher.distance(pos12, g1, g2)
    }
    fn contact(&self, pos12: &Isometry3<Real>, g1: &dyn Shape, g2: &dyn Shape, prediction: Real) -> Result<Option<Contact>, Unsupported> {
        DefaultQueryDispatcher.contact(pos12, g1, g2, prediction)
    }
    fn closest_points(&self, pos12: &Isometry3<Real>, g1: &dyn Shape, g2: &dyn Shape, max_dist: Real) -> Result<ClosestPoints, Unsupported> {
        DefaultQueryDispatcher.closest_points(pos12, g1, g2, max_dist)
    }
    fn cast_shapes(
        &self,
        pos12: &Isometry3<Real>,
        local_vel12: &Vector3<Real>,
        g1: &dyn Shape,
        g2: &dyn Shape,
        options: ShapeCastOptions,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        DefaultQueryDispatcher.cast_shapes(pos12, local_vel12, g1, g2, options)
    }
    fn cast_shapes_nonlinear(
        &self,
        motion1: &NonlinearRigidMotion,
        g1: &dyn Shape,
        motion2: &NonlinearRigidMotion,
        g2: &dyn Shape,
        start_time: Real,
        end_time: Real,
        stop_at_penetration: bool,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        DefaultQueryDispatcher.cast_shapes_nonlinear(motion1, g1, motion2, g2, start_time, end_time, stop_at_penetration)
    }
}

impl<M: Default + Clone, C: Default + Copy> PersistentQueryDispatcher<M, C> for Dispatcher {
    fn contact_manifolds(
        &self,
        pos12: &Isometry3<Real>,
        g1: &dyn Shape,
        g2: &dyn Shape,
        prediction: Real,
        manifolds: &mut Vec<ContactManifold<M, C>>,
        workspace: &mut Option<ContactManifoldsWorkspace>,
    ) -> Result<(), Unsupported> {
        match (g1.as_composite_shape(), g2.as_composite_shape()) {
            (Some(a), Some(b)) => {
                contact_manifolds_composite_shape_composite_shape(self, pos12, a, b, prediction, manifolds, workspace);
                Ok(())
            }
            _ => DefaultQueryDispatcher.contact_manifolds(pos12, g1, g2, prediction, manifolds, workspace),
        }
    }

    fn contact_manifold_convex_convex(
        &self,
        pos12: &Isometry3<Real>,
        g1: &dyn Shape,
        g2: &dyn Shape,
        normal_constraints1: Option<&dyn NormalConstraints>,
        normal_constraints2: Option<&dyn NormalConstraints>,
        prediction: Real,
        manifold: &mut ContactManifold<M, C>,
    ) -> Result<(), Unsupported> {
        let other = |s: &dyn Shape| matches!(s.shape_type(), ShapeType::Cuboid | ShapeType::Cylinder | ShapeType::ConvexPolyhedron);
        let fast = |s: &dyn Shape| s.as_convex_polyhedron().is_some_and(|h| Fast::of(h).is_some());
        // Pairs of these kinds go to `contact_manifold_pfm_pfm` in parry as well.
        if other(g1) && other(g2) && (fast(g1) || fast(g2)) {
            fn map(s: &dyn Shape) -> Option<(&dyn PolygonalFeatureMap, Real)> {
                match s.as_convex_polyhedron().and_then(Fast::of) {
                    Some(f) => Some((f, 0.)),
                    None => s.as_polygonal_feature_map(),
                }
            }
            if let (Some((a, ra)), Some((b, rb))) = (map(g1), map(g2)) {
                contact_manifold_pfm_pfm(pos12, a, ra, normal_constraints1, b, rb, normal_constraints2, prediction, manifold);
                return Ok(());
            }
        }
        DefaultQueryDispatcher.contact_manifold_convex_convex(pos12, g1, g2, normal_constraints1, normal_constraints2, prediction, manifold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_vertex_as_a_search_over_all() {
        // A rounded box with many vertices, flat sides included, where many are equally far.
        let mut points = Vec::new();
        for i in 0..24 {
            for j in 0..48 {
                let (u, v) = (std::f32::consts::PI * (i as f32 + 0.5) / 24., std::f32::consts::TAU * j as f32 / 48.);
                let n = Vector3::new(u.sin() * v.cos(), u.sin() * v.sin(), u.cos());
                points.push(Point3::from(n.component_mul(&Vector3::repeat(3.)) + n.map(|x| 9. * x.signum()) + Vector3::new(30., -5., 12.)));
            }
        }
        let shape = crate::face_normal::convex_hull(&points).unwrap();
        let hull = shape.as_convex_polyhedron().unwrap();
        let fast = Fast::of(hull).unwrap();
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / 8388608. - 1.
        };
        for k in 0..60_000 {
            let mut d = Vector3::new(random(), random(), random()) * [1e-3f32, 1., 40.][k % 3];
            if k % 5 == 0 {
                d[k % 3] = 0.;
            }
            if k % 7 == 0 {
                d[(k + 1) % 3] *= 1e-6;
            }
            assert_eq!(fast.local_support_point(&d), hull.local_support_point(&d), "{d:?}");
        }
        assert_eq!(fast.local_support_point(&Vector3::zeros()), hull.local_support_point(&Vector3::zeros()));
        let looked: usize = FARTHEST.with(|f| f.borrow_mut().get(&(hull.points().as_ptr() as usize, hull.points().len())).unwrap().values().map(|v| v.len()).sum::<usize>());
        let cells = FARTHEST.with(|f| f.borrow_mut().get(&(hull.points().as_ptr() as usize, hull.points().len())).unwrap().len());
        assert!(looked < cells * hull.points().len() / 5, "{looked} vertices in {cells} cells of a hull with {}", hull.points().len());
    }
}
