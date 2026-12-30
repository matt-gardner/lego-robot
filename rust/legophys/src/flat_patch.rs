//! Exact contact patch of a flat convex face region against a convex polytope (cuboid / hull).
//!
//! A flat face resting on (or crossed by) a polytope has no unique support point: GJK/EPA
//! and parry's truncated support features return ONE witness that jumps between tied
//! corners from tick to tick (s1092 clipped cap under a box edge; s1063/s1271 3010 wall
//! face on a hull; s1280 stud cap on a hull face). Each jump moves the impulse lever arm by
//! the face size and pumps energy into a resting part.
//!
//! The depth along the face normal is linear along every polytope edge, so the patch's
//! extremes are exact at: polytope vertices whose projection lies on the region, polytope
//! edge points where the projection crosses the region boundary or the prediction band,
//! and the region's own vertices / boundary samples, paired with the polytope surface along
//! the normal (exact line-polytope entry). The deepest point plus up to 3 points of maximal
//! spread are returned. Frame 1 holds the region; `pose` maps polytope frame 2 -> frame 1.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::shape::Shape;

pub(crate) type D = Vector3<f64>;

/// A planar convex face region in frame 1: outward normal `f`, plane f.x = `off`,
/// candidate points on it (vertices, boundary samples), a containment test for points on
/// the plane, and the parameters t in [0,1] where a segment p0 + t dp on the plane
/// crosses the region boundary.
pub(crate) struct Region<'a> {
    pub f: D,
    pub off: f64,
    pub points: Vec<D>,
    pub inside: &'a dyn Fn(&D) -> bool,
    pub crossings: &'a dyn Fn(&D, &D, &mut dyn FnMut(f64)),
}

/// Vertices and edges of a cuboid or convex-hull leaf, in its own frame.
pub(crate) fn polytope(other: &dyn Shape) -> Option<(Vec<Point3<f32>>, Vec<(usize, usize)>)> {
    if let Some(c) = other.as_cuboid() {
        let h = c.half_extents;
        let v: Vec<Point3<f32>> = (0..8)
            .map(|k| Point3::new(if k & 1 == 0 { -h.x } else { h.x }, if k & 2 == 0 { -h.y } else { h.y }, if k & 4 == 0 { -h.z } else { h.z }))
            .collect();
        let mut e = Vec::new();
        for a in 0..8usize {
            for bit in [1usize, 2, 4] {
                if a & bit == 0 {
                    e.push((a, a | bit));
                }
            }
        }
        Some((v, e))
    } else if let Some(h) = other.as_convex_polyhedron() {
        Some((h.points().to_vec(), h.edges().iter().map(|e| (e.vertices[0] as usize, e.vertices[1] as usize)).collect()))
    } else {
        None
    }
}

/// Region of a box face (frame 1 = the box frame): face `axis`, side `s` (+1/-1).
pub(crate) fn box_face_inside(half: Vector3<f32>, axis: usize) -> impl Fn(&D) -> bool {
    let h = half.cast::<f64>();
    let tol = 1e-7 * (1. + h.norm());
    move |p: &D| (0..3).all(|j| j == axis || p[j].abs() <= h[j] + tol)
}

pub(crate) fn box_face_crossings(half: Vector3<f32>, axis: usize) -> impl Fn(&D, &D, &mut dyn FnMut(f64)) {
    let h = half.cast::<f64>();
    move |p0: &D, dp: &D, visit: &mut dyn FnMut(f64)| {
        for j in 0..3 {
            if j == axis || dp[j].abs() < 1e-12 {
                continue;
            }
            for s in [-1., 1.] {
                let way = s * h[j] - p0[j];
                // Clearly before or behind the segment: no division needed.
                if way * dp[j] < 0. || way.abs() > dp[j].abs() * (1. + 1e-9) {
                    continue;
                }
                visit(way / dp[j]);
            }
        }
    }
}

pub(crate) fn box_face_points(half: Vector3<f32>, axis: usize, s: f64) -> Vec<D> {
    let h = half.cast::<f64>();
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .iter()
        .map(|&(a, b)| {
            let mut p = D::zeros();
            p[axis] = s * h[axis];
            p[u] = a * h[u];
            p[v] = b * h[v];
            p
        })
        .collect()
}

/// Vertices near a plane, then the other ends of edges that have one of them; how many the former are; and these edges,
/// by where their ends stand in that list. In the polytope's order.
struct Near {
    vertices: Vec<u32>,
    count: usize,
    edges: Vec<(u32, u32)>,
}

impl Near {
    fn new(points: usize, edges: impl Iterator<Item = (usize, usize)>, far: impl Fn(usize) -> bool) -> std::rc::Rc<Near> {
        let mut vertices: Vec<u32> = (0..points as u32).filter(|&i| !far(i as usize)).collect();
        let count = vertices.len();
        let mut place = vec![u32::MAX; points];
        vertices.iter().enumerate().for_each(|(k, &i)| place[i as usize] = k as u32);
        let mut at = |i: usize| {
            if place[i] == u32::MAX {
                place[i] = vertices.len() as u32;
                vertices.push(i as u32);
            }
            place[i]
        };
        let edges = edges.filter(|&(a, b)| !(far(a) && far(b))).map(|(a, b)| (at(a), at(b))).collect();
        std::rc::Rc::new(Near { vertices, count, edges })
    }
}

thread_local! {
    /// By vertex buffer, rounded direction and rounded level.
    static NEAR: std::cell::RefCell<crate::face_normal::ByAddress<(usize, usize, [i32; 3], i32), std::rc::Rc<Near>>> = std::cell::RefCell::default();
}

/// All vertices with `along`.q <= `level`, all edges that have one, and a few more. Jaw hulls have thousands of vertices
/// and turn little from step to step, so what lies near for all directions and levels around these is remembered.
fn near(points: &[Point3<f32>], edges: impl Iterator<Item = (usize, usize)>, along: &Vector3<f32>, level: f32) -> std::rc::Rc<Near> {
    const TURN: f32 = 256.; // Directions per unit length.
    const STEP: f32 = 0.5; // Of the level, mm.
    let cell = [0, 1, 2].map(|k| (along[k] * TURN).round() as i32);
    let height = (level / STEP).ceil();
    if points.len() < 32 || !height.is_finite() || height.abs() > 1e6 {
        return Near::new(points.len(), edges, |_| false);
    }
    let key = (points.as_ptr() as usize, points.len(), cell, height as i32);
    NEAR.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(known) = cache.get(&key) {
            return known.clone();
        }
        let middle = Vector3::from(cell.map(|k| k as f32 / TURN));
        // Every component of the direction is off by half a cell at most; the rest is for rounding.
        let beyond = |q: &Point3<f32>| middle.dot(&q.coords) > height * STEP + 0.9 / TURN * q.coords.norm() + 1e-3;
        let far: Vec<bool> = points.iter().map(beyond).collect();
        let found = Near::new(points.len(), edges, |i| far[i]);
        cache.insert(key, found.clone());
        found
    })
}

/// (gap, point on the region, point on the polytope), frame 1; at most 4, deepest first.
pub(crate) fn patch(r: &Region, other: &dyn Shape, pose: &Isometry3<f32>, prediction: f32) -> Option<Vec<(f64, D, D)>> {
    let hull = other.as_convex_polyhedron();
    let (corners, sides) = if hull.is_none() { polytope(other)? } else { Default::default() };
    let pv = hull.map_or(&corners[..], |h| h.points());
    let edge = |k: usize| hull.map_or_else(|| sides[k], |h| (h.edges()[k].vertices[0] as usize, h.edges()[k].vertices[1] as usize));
    let edges = hull.map_or(sides.len(), |h| h.edges().len());
    let planes = crate::face_normal::faces(other)?;
    let f = r.f;
    let pred = prediction as f64;
    let gap_of = |x: &D| f.dot(x) - r.off;
    let inv = pose.inverse();
    // Entry of the line p + t f into the polytope (clipping in frame 2); None as soon as it is known to lie beyond
    // the prediction distance, where the caller drops it (jaw hulls have thousands of faces).
    let entry = |p: &D| -> Option<f64> {
        let o = inv * Point3::from(p.cast::<f32>());
        let d = inv.rotation * f.cast::<f32>();
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for (nn, dd, _) in planes.iter() {
            let (a, b) = (nn.dot(&d) as f64, (dd - nn.dot(&o.coords)) as f64);
            if a.abs() < 1e-12 {
                if b < 0. {
                    return None;
                }
                continue;
            }
            let t = b / a;
            if a > 0. { hi = hi.min(t) } else { lo = lo.max(t) }
            if lo > pred || lo > hi {
                return None;
            }
        }
        (lo <= hi && lo.is_finite()).then_some(lo)
    };
    let mut pts: Vec<(f64, D, D)> = Vec::new();
    // Gaps in the polytope's own frame, single precision: enough to drop everything clearly beyond the prediction
    // distance; what remains is placed and tested exactly.
    const FAR: f32 = 1e-2;
    let along = inv.rotation * f.cast::<f32>();
    let level = (r.off - f.dot(&pose.translation.vector.cast::<f64>())) as f32 + prediction + FAR;
    let near = near(pv, (0..edges).map(edge), &along, level);
    // Each vertex: whether it is too far, where it is, its gap, and its foot on the plane.
    let placed: Vec<(bool, D, f64, D)> = near
        .vertices
        .iter()
        .map(|&i| {
            let x = (*pose * pv[i as usize]).coords.cast::<f64>();
            let g = gap_of(&x);
            (along.dot(&pv[i as usize].coords) > level, x, g, x - f * g)
        })
        .collect();
    for &(_, x, g, p) in placed[..near.count].iter().filter(|v| !v.0) {
        if g <= pred && (r.inside)(&p) {
            pts.push((g, p, x));
        }
    }
    let push = |x: D, pts: &mut Vec<(f64, D, D)>| {
        let g = gap_of(&x);
        let p = x - f * g;
        if g <= pred && (r.inside)(&p) {
            pts.push((g, p, x));
        }
    };
    for &(a, b) in &near.edges {
        let ((far0, x0, g0, p0), (far1, x1, _, _)) = (&placed[a as usize], &placed[b as usize]);
        // The gap is linear along an edge: with both ends beyond the prediction distance no point of it qualifies.
        if *far0 && *far1 {
            continue;
        }
        let dx = x1 - x0;
        let gd = f.dot(&dx);
        let dp = dx - f * gd;
        let mut visit = |t: f64| {
            if (0.0..=1.0).contains(&t) {
                push(x0 + dx * t, &mut pts);
            }
        };
        (r.crossings)(p0, &dp, &mut visit);
        if gd.abs() > 1e-12 {
            visit((pred - g0) / gd);
        }
    }
    for p in &r.points {
        if !(r.inside)(p) {
            continue;
        }
        if let Some(t) = entry(p) {
            if t <= pred {
                pts.push((t, *p, p + f * t));
            }
        }
    }
    // Ties go to the point that would stand last if all were sorted by gap, in the order found where gaps are equal.
    let place = |a: usize, b: usize| pts[a].0.total_cmp(&pts[b].0).then(a.cmp(&b));
    let first = (0..pts.len()).min_by(|&a, &b| place(a, b))?;
    let best = |without: &[usize], size: &dyn Fn(&D) -> f64| {
        let mut best: Option<(f64, usize)> = None;
        for i in (0..pts.len()).filter(|i| !without.contains(i)) {
            let s = size(&pts[i].1);
            if best.is_none_or(|(b, j)| s.total_cmp(&b).then_with(|| place(i, j)).is_gt()) {
                best = Some((s, i));
            }
        }
        best
    };
    // Deepest, farthest from it, then the points maximising the triangle and the quad area
    // (face_clip's reduction): a supported face keeps its corners.
    let area = |a: &D, b: &D, c: &D| (b - a).cross(&(c - a)).dot(&f);
    let mut keep = vec![first];
    let p0 = pts[first].1;
    if let Some((_, i1)) = best(&keep, &|p| (p - p0).norm()).filter(|b| b.0 > 0.1) {
        keep.push(i1);
        let p1 = pts[i1].1;
        if let Some((_, i2)) = best(&keep, &|p| area(&p0, &p1, p).abs()).filter(|b| b.0 > 1e-3) {
            keep.push(i2);
            let side = -area(&p0, &p1, &pts[i2].1).signum();
            if let Some((_, i3)) = best(&keep, &|p| side * area(&p0, &p1, p)).filter(|b| b.0 > 1e-3) {
                keep.push(i3);
            }
        }
    }
    Some(keep.into_iter().map(|i| pts[i]).collect())
}

#[test]
fn what_is_near_is_never_left_out() {
    // A thousand points on an ellipsoid, joined in a ring; many directions and levels.
    let points: Vec<Point3<f32>> = (0..1000).map(|i| {
        let (z, a) = (1. - (i as f32 + 0.5) / 500., i as f32 * 2.4);
        Point3::new(20. * (1. - z * z).sqrt() * a.cos(), 9. * (1. - z * z).sqrt() * a.sin(), 60. * z + 30.)
    }).collect();
    let edges = |k: usize| (k, (k + 1) % 1000);
    let mut left_out = 0;
    for k in 0..2000 {
        let a = k as f32 * 0.0137;
        let along = Vector3::new(a.cos() * (0.7 * a).sin(), a.sin() * (0.7 * a).sin(), (0.7 * a).cos()).normalize();
        let level = points.iter().map(|q| along.dot(&q.coords)).fold(f32::INFINITY, f32::min) + 0.61 + (k % 7) as f32 * 0.3;
        let found = near(&points, (0..1000).map(edges), &along, level);
        let far = |i: usize| along.dot(&points[i].coords) > level;
        let kept: std::collections::HashSet<u32> = found.vertices[..found.count].iter().copied().collect();
        assert!((0..1000).filter(|&i| !far(i)).all(|i| kept.contains(&(i as u32))));
        let joined: std::collections::HashSet<(u32, u32)> = found.edges.iter().map(|&(a, b)| (found.vertices[a as usize], found.vertices[b as usize])).collect();
        assert!((0..1000).map(edges).filter(|&(a, b)| !(far(a) && far(b))).all(|(a, b)| joined.contains(&(a as u32, b as u32))));
        left_out += 1000 - found.count;
    }
    assert!(left_out > 2000 * 800, "{left_out}");
}
