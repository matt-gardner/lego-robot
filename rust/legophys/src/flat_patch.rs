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
                visit((s * h[j] - p0[j]) / dp[j]);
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
    let far: Vec<bool> = pv.iter().map(|q| along.dot(&q.coords) > level).collect();
    let place = |i: usize| (*pose * pv[i]).coords.cast::<f64>();
    let push = |x: D, pts: &mut Vec<(f64, D, D)>| {
        let g = gap_of(&x);
        let p = x - f * g;
        if g <= pred && (r.inside)(&p) {
            pts.push((g, p, x));
        }
    };
    for i in (0..pv.len()).filter(|&i| !far[i]) {
        push(place(i), &mut pts);
    }
    for (a, b) in (0..edges).map(edge) {
        // The gap is linear along an edge: with both ends beyond the prediction distance no point of it qualifies.
        if far[a] && far[b] {
            continue;
        }
        let (x0, x1) = (place(a), place(b));
        let dx = x1 - x0;
        let (p0, dp) = (x0 - f * gap_of(&x0), dx - f * f.dot(&dx));
        let mut visit = |t: f64| {
            if (0.0..=1.0).contains(&t) {
                push(x0 + dx * t, &mut pts);
            }
        };
        (r.crossings)(&p0, &dp, &mut visit);
        let gd = f.dot(&dx);
        if gd.abs() > 1e-12 {
            visit((pred - gap_of(&x0)) / gd);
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
    if pts.is_empty() {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Deepest, farthest from it, then the points maximising the triangle and the quad area
    // (face_clip's reduction): a supported face keeps its corners.
    let area = |a: &D, b: &D, c: &D| (b - a).cross(&(c - a)).dot(&f);
    let mut keep = vec![0usize];
    let p0 = pts[0].1;
    if let Some(i1) = (1..pts.len()).max_by(|&a, &b| (pts[a].1 - p0).norm().total_cmp(&(pts[b].1 - p0).norm())) {
        if (pts[i1].1 - p0).norm() > 0.1 {
            keep.push(i1);
            let p1 = pts[i1].1;
            if let Some(i2) = (1..pts.len()).filter(|i| *i != i1).max_by(|&a, &b| area(&p0, &p1, &pts[a].1).abs().total_cmp(&area(&p0, &p1, &pts[b].1).abs())) {
                let s2 = area(&p0, &p1, &pts[i2].1);
                if s2.abs() > 1e-3 {
                    keep.push(i2);
                    if let Some(i3) = (1..pts.len()).filter(|i| !keep.contains(i)).max_by(|&a, &b| (-s2.signum() * area(&p0, &p1, &pts[a].1)).total_cmp(&(-s2.signum() * area(&p0, &p1, &pts[b].1)))) {
                        if -s2.signum() * area(&p0, &p1, &pts[i3].1) > 1e-3 {
                            keep.push(i3);
                        }
                    }
                }
            }
        }
    }
    Some(keep.into_iter().map(|i| pts[i]).collect())
}
