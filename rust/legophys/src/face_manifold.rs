//! Face-on-face witnesses for dynamic catalog polyhedral leaf pairs (0.6.6).
//!
//! parry's polygonal-feature generator truncates every convex-polyhedron face
//! to its first four vertices. A large hull face (e.g. a 20-vertex plate top)
//! therefore clips against an arbitrary sliver, and a box lying on it gets a
//! single GJK witness per leaf pair; the rows then take turns carrying load
//! (period-4/5 chatter, 0.2-0.3 mm cycles). For a manifold whose normal is
//! within FACE_COS of a face on each leaf, this replaces the witnesses with the
//! full incident face clipped against the full reference face (all vertices).
use super::V;
use rapier3d::{
    na::{Isometry3, Point3},
    parry::{
        query::{ContactManifold, TrackedContact},
        shape::{PackedFeatureId, Shape, SharedShape},
    },
};

/// Face selection tolerance: normals within ~8 degrees.
const FACE_COS: f64 = 0.99;

type Face = (V, Vec<Point3<f64>>);

fn faces(shape: &dyn Shape) -> Option<Vec<Face>> {
    if let Some(c) = shape.as_cuboid() {
        let h = c.half_extents.cast::<f64>();
        let mut out = Vec::new();
        for axis in 0..3 {
            for sign in [1., -1.] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut n = V::zeros();
                n[axis] = sign;
                let corner = |a: f64, b: f64| {
                    let mut p = Point3::origin();
                    p[axis] = sign * h[axis];
                    p[u] = a * h[u];
                    p[v] = b * h[v];
                    p
                };
                let mut poly = vec![corner(-1., -1.), corner(1., -1.), corner(1., 1.), corner(-1., 1.)];
                if sign < 0. {
                    poly.reverse();
                }
                out.push((n, poly));
            }
        }
        return Some(out);
    }
    let p = shape.as_convex_polyhedron()?;
    let pts = p.points();
    let adj = p.vertices_adj_to_face();
    Some(
        p.faces()
            .iter()
            .map(|f| {
                let i = f.first_vertex_or_edge as usize;
                let n = f.num_vertices_or_edges as usize;
                (f.normal.into_inner().cast::<f64>(), adj[i..i + n].iter().map(|&v| pts[v as usize].cast::<f64>()).collect())
            })
            .collect(),
    )
}

/// Keep the part of `poly` on the inner side of plane (normal m through q).
fn clip(poly: Vec<Point3<f64>>, q: Point3<f64>, m: V) -> Vec<Point3<f64>> {
    let mut out = Vec::new();
    if poly.is_empty() {
        return out;
    }
    let d = |p: &Point3<f64>| (p - q).dot(&m);
    let mut prev = *poly.last().unwrap();
    for cur in poly {
        let (dp, dc) = (d(&prev), d(&cur));
        if (dp <= 0.) != (dc <= 0.) {
            out.push(prev + (cur - prev) * (dp / (dp - dc)));
        }
        if dc <= 0. {
            out.push(cur);
        }
        prev = cur;
    }
    out
}

fn leaf<'a>(shape: &'a SharedShape, id: u32) -> &'a dyn Shape {
    match shape.as_compound() {
        Some(c) => c.shapes()[id as usize].1.as_ref(),
        None => shape.as_ref(),
    }
}

/// Clipped face patch in leaf-1 coordinates: (point on 1, point on 2 in
/// leaf-1 frame, gap), plus the reference normal; None if not face-on-face.
fn patch(
    s1: &dyn Shape,
    s2: &dyn Shape,
    pose12: &Isometry3<f64>,
    n: V,
    prediction: f64,
) -> Option<(V, Vec<(Point3<f64>, Point3<f64>, f64)>, usize, usize)> {
    let f1 = faces(s1)?;
    let f2 = faces(s2)?;
    let (rn, rpoly) = f1.iter().max_by(|a, b| a.0.dot(&n).total_cmp(&b.0.dot(&n)))?;
    if rn.dot(&n) < FACE_COS {
        return None;
    }
    let (inn, ipoly) = f2
        .iter()
        .map(|(m, p)| (pose12.rotation * m, p))
        .min_by(|a, b| a.0.dot(rn).total_cmp(&b.0.dot(rn)))?;
    if inn.dot(rn) > -FACE_COS {
        return None;
    }
    let mut poly: Vec<_> = ipoly.iter().map(|p| pose12 * p).collect();
    for k in 0..rpoly.len() {
        let (a, b) = (rpoly[k], rpoly[(k + 1) % rpoly.len()]);
        let side = (b - a).cross(rn);
        let Some(side) = side.try_normalize(1e-12) else { continue };
        poly = clip(poly, a, side);
    }
    let mut out: Vec<(Point3<f64>, Point3<f64>, f64)> = Vec::new();
    for p in poly {
        let gap = (p - rpoly[0]).dot(rn);
        if gap > prediction || out.iter().any(|(_, q, _)| (q - p).norm() < 1e-6) {
            continue;
        }
        out.push((p - rn * gap, p, gap));
    }
    Some((*rn, out, rpoly.len(), ipoly.len()))
}

/// Replace the witnesses of face-on-face polyhedral leaf manifolds.
/// `relative` is body 2 in body 1's frame (f64).
pub(crate) fn refine(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f64>,
    prediction: f64,
    manifolds: &mut [ContactManifold<(), V>],
) {
    for m in manifolds.iter_mut() {
        if m.points.is_empty() {
            continue;
        }
        let (s1, s2) = (leaf(first, m.subshape1), leaf(second, m.subshape2));
        let pos1 = m.subshape_pos1.map_or(Isometry3::identity(), |p| p.cast::<f64>());
        let pos2 = m.subshape_pos2.map_or(Isometry3::identity(), |p| p.cast::<f64>());
        let pose12 = pos1.inverse() * relative * pos2;
        let n = m.local_n1.cast::<f64>();
        let Some(n) = n.try_normalize(1e-9) else { continue };
        let Some((_rn, pts, nref, ninc)) = patch(s1, s2, &pose12, n, prediction) else { continue };
        // v2: act only where parry's 4-vertex face truncation can have
        // starved the manifold (a face with >4 vertices, <3 witnesses), keep
        // parry's normal, and carry the full previous load across the new
        // witnesses so resting contacts are not re-solved from cold.
        if (nref <= 4 && ninc <= 4) || m.points.len() >= 3 || pts.len() <= m.points.len() {
            continue;
        }
        let old = std::mem::take(&mut m.points);
        let total: V = old.iter().map(|o| o.data).sum();
        let share = total / pts.len() as f64;
        let inv12 = pose12.inverse();
        for (p1, p2, gap) in pts {
            let mut t = TrackedContact::new(
                p1.cast::<f32>(),
                (inv12 * p2).cast::<f32>(),
                PackedFeatureId::UNKNOWN,
                PackedFeatureId::UNKNOWN,
                gap as f32,
            );
            t.data = share;
            m.points.push(t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::parry::query::PersistentQueryDispatcher;

    /// A 20-vertex polygonal plate (hull) with a box lying on its top face far
    /// from its first four vertices: parry gives one witness; refine gives the
    /// box's four corners.
    #[test]
    fn box_on_large_hull_face_gets_full_patch() {
        let mut pts = Vec::new();
        for k in 0..20 {
            let a = k as f32 * std::f32::consts::TAU / 20.;
            for z in [-1.6f32, 0.] {
                pts.push(Point3::new(96. * a.cos(), 64. * a.sin(), z));
            }
        }
        let hull = SharedShape::convex_hull(&pts).unwrap();
        let cube = SharedShape::cuboid(4., 2., 0.8);
        let rel = Isometry3::translation(0., 0., 0.8 - 0.003);
        let mut ms = Vec::new();
        let mut ws = None;
        rapier3d::parry::query::DefaultQueryDispatcher
            .contact_manifolds(&rel.cast(), hull.as_ref(), cube.as_ref(), 0.02, &mut ms, &mut ws)
            .unwrap();
        let before: usize = ms.iter().map(|m| m.points.len()).sum();
        refine(&hull, &cube, &rel, 0.02, &mut ms);
        let after: Vec<_> = ms.iter().flat_map(|m| m.points.iter()).collect();
        println!("parry witnesses {before}, refined {}", after.len());
        assert_eq!(after.len(), 4);
        assert!(after.iter().all(|p| (p.dist + 0.003).abs() < 1e-4));
    }
}
