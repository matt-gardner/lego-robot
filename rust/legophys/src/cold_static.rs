//! Read-only static-box/convex-proxy overlap via f64 separating axes.
//! This oracle is intentionally separate from solver rows and never changes them.
use super::V;
use rapier3d::{
    na::{Isometry3, Point3},
    parry::shape::SharedShape,
};
use std::sync::{Arc, OnceLock};

pub(crate) struct Poly {
    pub(crate) points: Vec<Point3<f64>>,
    normals: Vec<V>,
    edges: Vec<V>,
    pub(crate) faces: Arc<Vec<Vec<usize>>>,
    pub(crate) face_normals: Vec<V>,
    pub(crate) box_half: Option<V>,
    pub(crate) pose: Isometry3<f64>,
    min: V,
    max: V,
}

impl Poly {
    pub(crate) fn profile_sizes(&self) -> (usize, usize, usize) {
        (self.points.len(), self.normals.len(), self.edges.len())
    }
    fn overlaps_bounds(&self, min: &V, max: &V, prediction: f64) -> bool {
        !(0..3).any(|i| self.max[i] + prediction < min[i] || max[i] + prediction < self.min[i])
    }
}

fn local_poly(shape: &SharedShape, boxes_only: bool) -> Result<LocalPoly, ()> {
    let (points, normals, edges, faces, face_normals, box_half) =
        if let Some(cuboid) = shape.as_cuboid() {
            let h = cuboid.half_extents.cast::<f64>();
            let mut points = Vec::with_capacity(8);
            for x in [-h.x, h.x] {
                for y in [-h.y, h.y] {
                    for z in [-h.z, h.z] {
                        points.push(Point3::new(x, y, z));
                    }
                }
            }
            (
                points,
                vec![V::x(), V::y(), V::z()],
                vec![V::x(), V::y(), V::z()],
                vec![
                    vec![4, 6, 7, 5],
                    vec![0, 1, 3, 2],
                    vec![2, 3, 7, 6],
                    vec![0, 4, 5, 1],
                    vec![1, 5, 7, 3],
                    vec![0, 2, 6, 4],
                ],
                vec![V::x(), -V::x(), V::y(), -V::y(), V::z(), -V::z()],
                Some(h),
            )
        } else if let Some(poly) = shape.as_convex_polyhedron().filter(|_| !boxes_only) {
            let points: Vec<_> = poly.points().iter().map(|p| p.cast::<f64>()).collect();
            let mut normals = Vec::new();
            let mut faces = Vec::new();
            let mut face_normals = Vec::new();
            for face in poly.faces() {
                let start = face.first_vertex_or_edge as usize;
                let indices = &poly.vertices_adj_to_face()
                    [start..start + face.num_vertices_or_edges as usize];
                faces.push(indices.iter().map(|&i| i as usize).collect());
                face_normals.push(face.normal.cast::<f64>().into_inner());
                // Recompute in f64 from stored proxy vertices. Triangulating each
                // face also covers minute nonplanarity of merged f32 hull faces.
                for i in 1..indices.len() - 1 {
                    let a = points[indices[i] as usize] - points[indices[0] as usize];
                    let b = points[indices[i + 1] as usize] - points[indices[0] as usize];
                    if let Some(n) = a.cross(&b).try_normalize(1e-15) {
                        normals.push(n);
                    }
                }
            }
            let edges = poly
                .edges()
                .iter()
                .filter_map(|edge| {
                    (points[edge.vertices[1] as usize] - points[edge.vertices[0] as usize])
                        .try_normalize(1e-15)
                })
                .collect();
            (points, normals, edges, faces, face_normals, None)
        } else {
            return Err(());
        };
    if points.is_empty() || normals.is_empty() || edges.is_empty() {
        return Err(());
    }
    Ok(LocalPoly {
        points,
        normals,
        edges,
        faces: Arc::new(faces),
        face_normals,
        box_half,
    })
}

struct LocalPoly {
    points: Vec<Point3<f64>>,
    normals: Vec<V>,
    edges: Vec<V>,
    faces: Arc<Vec<Vec<usize>>>,
    face_normals: Vec<V>,
    box_half: Option<V>,
}
impl LocalPoly {
    fn place(&self, pose: &Isometry3<f64>) -> Poly {
        // Preserve the original pose*child composition and per-vector arithmetic;
        // caching already-transformed child points would change rounding order.
        let (points, min, max) = self.placed_points(pose);
        self.finish_place(pose, points, min, max)
    }
    fn placed_points(&self, pose: &Isometry3<f64>) -> (Vec<Point3<f64>>, V, V) {
        let points: Vec<_> = self.points.iter().map(|&p| pose * p).collect();
        let mut min = V::repeat(f64::INFINITY);
        let mut max = V::repeat(f64::NEG_INFINITY);
        for p in &points {
            min = min.inf(&p.coords);
            max = max.sup(&p.coords);
        }
        (points, min, max)
    }
    fn finish_place(
        &self,
        pose: &Isometry3<f64>,
        points: Vec<Point3<f64>>,
        min: V,
        max: V,
    ) -> Poly {
        let normals = self.normals.iter().map(|&n| pose.rotation * n).collect();
        let edges = self.edges.iter().map(|&n| pose.rotation * n).collect();
        let face_normals = self
            .face_normals
            .iter()
            .map(|&n| pose.rotation * n)
            .collect();
        Poly {
            points,
            normals,
            edges,
            min,
            max,
            faces: self.faces.clone(),
            face_normals,
            box_half: self.box_half,
            pose: *pose,
        }
    }
}

pub(crate) fn leaves(
    shape: &SharedShape,
    pose: &Isometry3<f64>,
    boxes_only: bool,
    out: &mut Vec<Poly>,
) -> Result<(), ()> {
    if let Some(compound) = shape.as_compound() {
        for (local, child) in compound.shapes() {
            leaves(child, &(pose * local.cast::<f64>()), boxes_only, out)?;
        }
        return Ok(());
    }
    out.push(local_poly(shape, boxes_only)?.place(pose));
    Ok(())
}

struct PreparedLeaf {
    child: Option<Isometry3<f32>>,
    geometry: LocalPoly,
}
struct PreparedShape {
    shape: SharedShape,
    leaves: Result<Vec<PreparedLeaf>, ()>,
}
impl PreparedShape {
    fn new(shape: &SharedShape) -> Self {
        let leaves = (|| {
            if let Some(compound) = shape.as_compound() {
                compound
                    .shapes()
                    .iter()
                    .map(|(child, leaf)| {
                        Ok(PreparedLeaf {
                            child: Some(*child),
                            geometry: local_poly(leaf, false)?,
                        })
                    })
                    .collect()
            } else {
                Ok(vec![PreparedLeaf {
                    child: None,
                    geometry: local_poly(shape, false)?,
                }])
            }
        })();
        Self {
            shape: shape.clone(),
            leaves,
        }
    }
    #[cfg(test)]
    fn place(&self, relative: &Isometry3<f64>) -> Result<Vec<Poly>, ()> {
        self.leaves
            .as_ref()
            .map_err(|_| ())?
            .iter()
            .map(|leaf| {
                let pose = leaf
                    .child
                    .map_or(*relative, |child| relative * child.cast::<f64>());
                Ok(leaf.geometry.place(&pose))
            })
            .collect()
    }
    fn place_candidates(
        &self,
        relative: &Isometry3<f64>,
        statics: &[Poly],
        prediction: f64,
    ) -> Result<Vec<(usize, Poly)>, ()> {
        let leaves = self.leaves.as_ref().map_err(|_| ())?;
        let mut output = Vec::new();
        let mut point_count = 0;
        for (index, leaf) in leaves.iter().enumerate() {
            let pose = leaf
                .child
                .map_or(*relative, |child| relative * child.cast::<f64>());
            let (points, min, max) = leaf.geometry.placed_points(&pose);
            point_count += points.len();
            // This is the identical exact-vertex AABB predicate in pair_axis,
            // merely before rotating/allocating normals and edges. No expanded
            // geometry approximation, epsilon or collision threshold is added.
            if !statics
                .iter()
                .any(|a| a.overlaps_bounds(&min, &max, prediction))
            {
                continue;
            }
            output.push((index, leaf.geometry.finish_place(&pose, points, min, max)));
        }
        crate::narrow_profile::cull(leaves.len(), leaves.len() - output.len(), point_count);
        Ok(output)
    }
}

/// Derived immutable geometry only: never serialize it or retain a world pose.
#[derive(Default)]
pub(crate) struct GeometryCache(OnceLock<PreparedShape>);
impl GeometryCache {
    #[cfg(test)]
    pub(crate) fn place(
        &self,
        shape: &SharedShape,
        relative: &Isometry3<f64>,
    ) -> Result<Vec<Poly>, ()> {
        let was_ready = self.0.get().is_some();
        let prepared = self.0.get_or_init(|| PreparedShape::new(shape));
        // Holding the source Arc prevents address reuse. Copy-on-write or a
        // replaced geometry gets a different Arc and must not reuse this cache.
        if !Arc::ptr_eq(&prepared.shape.0, &shape.0) {
            crate::narrow_profile::cache(false, true);
            return PreparedShape::new(shape).place(relative);
        }
        crate::narrow_profile::cache(was_ready, false);
        prepared.place(relative)
    }
    pub(crate) fn place_candidates(
        &self,
        shape: &SharedShape,
        relative: &Isometry3<f64>,
        statics: &[Poly],
        prediction: f64,
    ) -> Result<Vec<(usize, Poly)>, ()> {
        let was_ready = self.0.get().is_some();
        let prepared = self.0.get_or_init(|| PreparedShape::new(shape));
        if !Arc::ptr_eq(&prepared.shape.0, &shape.0) {
            crate::narrow_profile::cache(false, true);
            return PreparedShape::new(shape).place_candidates(relative, statics, prediction);
        }
        crate::narrow_profile::cache(was_ready, false);
        prepared.place_candidates(relative, statics, prediction)
    }
}

fn pair_depth(a: &Poly, b: &Poly) -> Option<f64> {
    pair_axis(a, b, 0.).and_then(|(depth, _)| (depth > 0.).then_some(depth))
}

/// Signed escape depth and a first-to-second normal, with a predictive margin.
pub(crate) fn pair_axis(a: &Poly, b: &Poly, prediction: f64) -> Option<(f64, V)> {
    if !a.overlaps_bounds(&b.min, &b.max, prediction) {
        return None;
    }
    let projection = |poly: &Poly, axis: &V| {
        poly.points
            .iter()
            .map(|p| p.coords.dot(axis))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    let mut depth = f64::INFINITY;
    let mut normal = V::zeros();
    let mut test_axis = |axis: V| {
        let Some(axis) = axis.try_normalize(1e-12) else {
            return true;
        };
        let (amin, amax) = projection(a, &axis);
        let (bmin, bmax) = projection(b, &axis);
        // Both directed escape distances are needed for containment. Merely
        // taking interval intersection width underestimates contained shapes.
        let forward = amax - bmin;
        let backward = bmax - amin;
        let escape = forward.min(backward);
        if escape < -prediction {
            return false;
        }
        if escape < depth {
            depth = escape;
            normal = if forward <= backward { axis } else { -axis };
        }
        true
    };
    for &axis in a.normals.iter().chain(&b.normals) {
        if !test_axis(axis) {
            return None;
        }
    }
    for first in &a.edges {
        for second in &b.edges {
            if !test_axis(first.cross(second)) {
                return None;
            }
        }
    }
    depth.is_finite().then_some((depth, normal))
}

/// Maximum per-leaf-pair penetration, NOT a hull of a nonconvex compound and
/// NOT the global minimum translation resolving all compound contacts at once.
/// Err means this shape population is unsupported by this particular oracle.
pub(crate) fn depth(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f64>,
) -> Result<Option<f64>, ()> {
    let mut static_parts = Vec::new();
    let mut dynamic_parts = Vec::new();
    leaves(first, &Isometry3::identity(), true, &mut static_parts)?;
    leaves(second, relative, false, &mut dynamic_parts)?;
    let mut deepest: Option<f64> = None;
    for first in &static_parts {
        for second in &dynamic_parts {
            if let Some(d) = pair_depth(first, second) {
                deepest = Some(deepest.map_or(d, |old| old.max(d)));
            }
        }
    }
    Ok(deepest)
}

/// As `depth`, but leaf by leaf: polyhedral leaves of `second` get the exact
/// f64 SAT depth; the indices of its unsupported (round) leaves are returned
/// for the caller's own query. Err if `first` (static) is unsupported.
pub(crate) fn depth_partial(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f64>,
) -> Result<(Option<f64>, Vec<u32>), ()> {
    let mut static_parts = Vec::new();
    leaves(first, &Isometry3::identity(), true, &mut static_parts)?;
    let children: Vec<(Isometry3<f64>, SharedShape)> = match second.as_compound() {
        Some(c) => c.shapes().iter().map(|(p, s)| (relative * p.cast::<f64>(), s.clone())).collect(),
        None => vec![(*relative, second.clone())],
    };
    let mut deepest: Option<f64> = None;
    let mut unsupported = Vec::new();
    for (k, (pose, child)) in children.iter().enumerate() {
        let mut dynamic = Vec::new();
        if leaves(child, pose, false, &mut dynamic).is_err() {
            unsupported.push(k as u32);
            continue;
        }
        for a in &static_parts {
            for b in &dynamic {
                if let Some(d) = pair_depth(a, b) {
                    deepest = Some(deepest.map_or(d, |old| old.max(d)));
                }
            }
        }
    }
    Ok((deepest, unsupported))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(poly: &Poly) -> Vec<u64> {
        let mut out = Vec::new();
        for p in &poly.points {
            out.extend(p.coords.iter().map(|v| v.to_bits()));
        }
        for n in poly
            .normals
            .iter()
            .chain(&poly.edges)
            .chain(&poly.face_normals)
        {
            out.extend(n.iter().map(|v| v.to_bits()));
        }
        out.extend(poly.min.iter().chain(poly.max.iter()).map(|v| v.to_bits()));
        for face in poly.faces.iter() {
            out.push(face.len() as u64);
            out.extend(face.iter().map(|&i| i as u64));
        }
        out
    }

    #[test]
    fn local_geometry_cache_matches_uncached_pose_math_bit_for_bit() {
        let vertices: Vec<_> = [-2., 2.]
            .into_iter()
            .flat_map(|x| {
                [-3., 3.]
                    .into_iter()
                    .flat_map(move |y| [-4., 4.].into_iter().map(move |z| Point3::new(x, y, z)))
            })
            .collect();
        let shape = SharedShape::compound(vec![
            (
                Isometry3::new(
                    rapier3d::na::Vector3::new(7., -11., 3.),
                    rapier3d::na::Vector3::new(0.3, -0.5, 0.2),
                ),
                SharedShape::cuboid(1., 2., 3.),
            ),
            (
                Isometry3::new(
                    rapier3d::na::Vector3::new(-2., 5., -7.),
                    rapier3d::na::Vector3::new(-0.2, 0.4, -0.7),
                ),
                SharedShape::convex_hull(&vertices).unwrap(),
            ),
        ]);
        let cache = GeometryCache::default();
        for angle in [0., 1e-12, 0.3, -1.7, std::f64::consts::PI] {
            let pose = Isometry3::new(
                V::new(17., -23., 41.),
                V::new(angle, angle * 0.7, angle * (-0.3)),
            );
            let mut plain = Vec::new();
            leaves(&shape, &pose, false, &mut plain).unwrap();
            let placed = cache.place(&shape, &pose).unwrap();
            assert_eq!(plain.len(), placed.len());
            for (a, b) in plain.iter().zip(&placed) {
                assert_eq!(bits(a), bits(b));
            }
        }
        // A geometry replacement must not reuse the first shape's topology.
        let replacement = SharedShape::cuboid(9., 8., 7.);
        let mut plain = Vec::new();
        leaves(&replacement, &Isometry3::identity(), false, &mut plain).unwrap();
        assert_eq!(
            bits(&cache.place(&replacement, &Isometry3::identity()).unwrap()[0]),
            bits(&plain[0])
        );
    }

    #[test]
    fn copy_on_write_geometry_mutation_cannot_reuse_old_topology() {
        let cache = GeometryCache::default();
        let mut shape = SharedShape::cuboid(1., 2., 3.);
        let old = cache.place(&shape, &Isometry3::identity()).unwrap();
        shape.make_mut().as_cuboid_mut().unwrap().half_extents.x = 7.;
        let changed = cache.place(&shape, &Isometry3::identity()).unwrap();
        let mut plain = Vec::new();
        leaves(&shape, &Isometry3::identity(), false, &mut plain).unwrap();
        assert_eq!(bits(&changed[0]), bits(&plain[0]));
        assert_ne!(bits(&changed[0]), bits(&old[0]));
    }

    #[test]
    fn cached_unsupported_geometry_does_not_poison_a_new_shape() {
        let cache = GeometryCache::default();
        assert!(cache
            .place(&SharedShape::cylinder(2., 1.), &Isometry3::identity())
            .is_err());
        assert!(cache
            .place(&SharedShape::cuboid(1., 1., 1.), &Isometry3::identity())
            .is_ok());
    }

    #[test]
    fn skew_edges_separate_even_when_all_face_axes_overlap() {
        let rod = SharedShape::cuboid(2., 0.1, 0.1);
        let mut a = Vec::new();
        let mut b = Vec::new();
        leaves(&rod, &Isometry3::identity(), true, &mut a).unwrap();
        let pose = Isometry3::from_parts(
            V::new(0., 0.2449489742783178, 0.1732050807568877).into(),
            rapier3d::na::UnitQuaternion::from_euler_angles(
                0.,
                std::f64::consts::FRAC_PI_4,
                std::f64::consts::FRAC_PI_4,
            ),
        );
        leaves(&rod, &pose, false, &mut b).unwrap();
        for axis in a[0].normals.iter().chain(&b[0].normals) {
            let range = |poly: &Poly| {
                poly.points
                    .iter()
                    .map(|p| p.coords.dot(axis))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(v), hi.max(v))
                    })
            };
            let (amin, amax) = range(&a[0]);
            let (bmin, bmax) = range(&b[0]);
            assert!(amax > bmin && bmax > amin);
        }
        assert_eq!(pair_depth(&a[0], &b[0]), None); // Requires an edge-cross-edge axis.
    }

    #[test]
    fn partial_depth_is_exact_on_polyhedral_leaves_and_defers_round_ones() {
        // Table top at z = 0; a compound of a box resting 0.1 mm deep and a
        // cylinder: the box gets the exact SAT depth, the cylinder is deferred.
        let table = SharedShape::compound(vec![(Isometry3::translation(0., 0., -10.), SharedShape::cuboid(400., 400., 10.))]);
        let body = SharedShape::compound(vec![
            (Isometry3::identity(), SharedShape::cuboid(4., 4., 1.)),
            (Isometry3::translation(0., 0., 5.), SharedShape::cylinder(1., 2.)),
        ]);
        let (d, round) = depth_partial(&table, &body, &Isometry3::translation(0., 0., 0.9)).unwrap();
        assert!((d.unwrap() - 0.1).abs() < 1e-5, "{d:?}");
        assert_eq!(round, vec![1]);
        let (d, _) = depth_partial(&table, &body, &Isometry3::translation(0., 0., 1.)).unwrap();
        assert_eq!(d, None);
        assert!(depth(&table, &body, &Isometry3::identity()).is_err());
    }

    #[test]
    fn containment_touching_separation_and_compound_void() {
        let outer = SharedShape::cuboid(10., 10., 10.);
        let inner = SharedShape::cuboid(1., 1., 1.);
        assert_eq!(
            depth(&outer, &inner, &Isometry3::identity()).unwrap(),
            Some(11.)
        );
        assert_eq!(
            depth(&outer, &inner, &Isometry3::translation(11., 0., 0.)).unwrap(),
            None
        );
        assert_eq!(
            depth(&outer, &inner, &Isometry3::translation(12., 0., 0.)).unwrap(),
            None
        );
        let split = SharedShape::compound(vec![
            (Isometry3::translation(-3., 0., 0.), inner.clone()),
            (Isometry3::translation(3., 0., 0.), inner.clone()),
        ]);
        assert_eq!(depth(&split, &inner, &Isometry3::identity()).unwrap(), None);
        assert!(depth(
            &outer,
            &SharedShape::cylinder(1., 1.),
            &Isometry3::identity()
        )
        .is_err());
    }
}
