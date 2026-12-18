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
    pub crossings: &'a dyn Fn(&D, &D) -> Vec<f64>,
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

pub(crate) fn box_face_crossings(half: Vector3<f32>, axis: usize) -> impl Fn(&D, &D) -> Vec<f64> {
    let h = half.cast::<f64>();
    move |p0: &D, dp: &D| {
        let mut ts = Vec::new();
        for j in 0..3 {
            if j == axis || dp[j].abs() < 1e-12 {
                continue;
            }
            for s in [-1., 1.] {
                ts.push((s * h[j] - p0[j]) / dp[j]);
            }
        }
        ts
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
    let (pv, pe) = polytope(other)?;
    let pfaces = crate::face_normal::faces(other)?;
    let f = r.f;
    let pred = prediction as f64;
    let gap_of = |x: &D| f.dot(x) - r.off;
    let inv = pose.inverse();
    // Entry of the line p + t f into the polytope (clipping in frame 2).
    let entry = |p: &D| -> Option<f64> {
        let o = inv * Point3::from(p.cast::<f32>());
        let d = inv.rotation * f.cast::<f32>();
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for (nn, dd, _) in &pfaces {
            let (a, b) = (nn.dot(&d) as f64, (*dd - nn.dot(&o.coords)) as f64);
            if a.abs() < 1e-12 {
                if b < 0. {
                    return None;
                }
                continue;
            }
            let t = b / a;
            if a > 0. { hi = hi.min(t) } else { lo = lo.max(t) }
        }
        (lo <= hi && lo.is_finite()).then_some(lo)
    };
    let mut pts: Vec<(f64, D, D)> = Vec::new();
    let xs: Vec<D> = pv.iter().map(|q| (*pose * q).coords.cast::<f64>()).collect();
    let push = |x: D, pts: &mut Vec<(f64, D, D)>| {
        let g = gap_of(&x);
        let p = x - f * g;
        if g <= pred && (r.inside)(&p) {
            pts.push((g, p, x));
        }
    };
    for x in &xs {
        push(*x, &mut pts);
    }
    for &(a, b) in &pe {
        let (x0, x1) = (xs[a], xs[b]);
        let dx = x1 - x0;
        let (p0, dp) = (x0 - f * gap_of(&x0), dx - f * f.dot(&dx));
        let mut ts = (r.crossings)(&p0, &dp);
        let gd = f.dot(&dx);
        if gd.abs() > 1e-12 {
            ts.push((pred - gap_of(&x0)) / gd);
        }
        for t in ts {
            if (0.0..=1.0).contains(&t) {
                push(x0 + dx * t, &mut pts);
            }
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
    // Touching tier (s1536): a tilted region crossed by a polytope edge touches along a SEGMENT whose gap
    // grows along it, while the band also admits region boundary points tens of um away. The spread-only
    // reduction kept the deepest point plus 3 far in-band rim points (17-71 um, speculative) and dropped the
    // touching segment's far end: one load-bearing row, no lever arm. Points within the contact slop of the
    // deepest (the solver's 5 um: rows inside it are "touching" at contact resolution; face_clip's
    // COPLANAR_SLOP_MM) are reduced first, including the exact points where polytope edges leave that slop
    // band (the touching segment's ends); remaining slots are filled from the rest as before.
    // Off: LEGOPHYS_FLAT_PATCH_SPREAD_ONLY=1.
    let tiered = !crate::env_on("LEGOPHYS_FLAT_PATCH_SPREAD_ONLY");
    if tiered {
        let touch = pts[0].0 + SLOP_MM;
        for &(a, b) in &pe {
            let (x0, x1) = (xs[a], xs[b]);
            let dx = x1 - x0;
            let gd = f.dot(&dx);
            if gd.abs() > 1e-12 {
                let t = (touch - gap_of(&x0)) / gd;
                if (0.0..=1.0).contains(&t) {
                    push(x0 + dx * t, &mut pts);
                }
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    let n_touch = if tiered { pts.iter().take_while(|p| p.0 <= pts[0].0 + SLOP_MM * (1. + 1e-9)).count() } else { pts.len() };
    let mut keep = reduce4(&pts[..n_touch], &f);
    if keep.len() < 4 && n_touch < pts.len() {
        // fill from the rest: the point farthest from the kept set, repeatedly
        while keep.len() < 4 {
            let far = (n_touch..pts.len()).filter(|i| !keep.contains(i)).max_by(|&a, &b| {
                let da = keep.iter().map(|&k| (pts[a].1 - pts[k].1).norm()).fold(f64::INFINITY, f64::min);
                let db = keep.iter().map(|&k| (pts[b].1 - pts[k].1).norm()).fold(f64::INFINITY, f64::min);
                da.total_cmp(&db)
            });
            match far {
                Some(i) if keep.iter().all(|&k| (pts[i].1 - pts[k].1).norm() > 0.1) => keep.push(i),
                _ => break,
            }
        }
    }
    Some(keep.into_iter().map(|i| pts[i]).collect())
}

/// Contact slop (mm): the solver's touching resolution (rows within 5 um are "touching").
const SLOP_MM: f64 = 0.005;

/// Deepest (index 0, pts sorted by gap), farthest from it, then the points maximising the triangle and the
/// quad area (face_clip's reduction): a supported face keeps its corners. Indices into `pts`.
fn reduce4(pts: &[(f64, D, D)], f: &D) -> Vec<usize> {
    let area = |a: &D, b: &D, c: &D| (b - a).cross(&(c - a)).dot(f);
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
    keep
}
