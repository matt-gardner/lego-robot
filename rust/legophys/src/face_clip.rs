//! Full-face clipping for convex-hull leaf pairs (0.6.10).
//!
//! parry 0.17.6 (and 0.24.0, used by the Rapier oracle) builds a
//! polyhedron's support feature from only the FIRST 4 vertices of the best
//! face (`ConvexPolyhedron::local_support_feature`,
//! src/shape/convex_polyhedron.rs: `num_vertices_or_edges.min(4)`, with a
//! TODO to pick the 4 that maximise the area). Lego hull faces with rounded
//! or filleted corners have dozens of vertices, so the "face" handed to
//! polygonal clipping is a sliver at one corner and a plate resting on a
//! hull face gets a single contact point (s524: 911 hull / 28535 box, one row
//! 97 um deep at one edge). One point cannot carry the load at velocity
//! level; the F4 position projection then props the part up every tick and
//! ratchets the pile.
//!
//! This rebuilds such a leaf-pair manifold from the full face polygons:
//! the reference face (best aligned with the manifold normal) clips the
//! incident face (Sutherland-Hodgman against the reference side planes),
//! clipped points within the prediction distance become contacts, reduced to
//! at most 4 that keep the deepest point and maximise the supported area.
//! parry itself is untouched; manifolds whose leaves have no face with more
//! than 4 vertices are left exactly as parry produced them.
use rapier3d::na::{Isometry3, Point3, Unit, Vector3};
use rapier3d::parry::query::{ContactManifold, TrackedContact};
use rapier3d::parry::shape::{PackedFeatureId, PolygonalFeature, PolygonalFeatureMap, Shape};

type V = rapier3d::na::Vector3<f64>;

/// Support face polygon of a leaf for `dir` (leaf frame), in boundary order,
/// with its outward normal. Full face for hulls; parry's feature otherwise.
/// Facets whose vertices all lie within this distance (mm) of a hull face's support plane are the same face at
/// contact resolution: the solver's 5 um contact slop (a row within it is "touching"), so no contact row can tell
/// them from the plane. Derived from the contact model, not tuned.
const COPLANAR_SLOP_MM: f32 = 0.005;

/// Convex polygon (ordered) of points lying on a plane with unit normal `n` (projected onto it at offset `d`).
fn planar_hull(points: &[Point3<f32>], n: &Vector3<f32>, d: f32) -> Vec<Point3<f32>> {
    let u = if n.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
    let e1 = n.cross(&u).normalize();
    let e2 = n.cross(&e1);
    let mut p2: Vec<(f32, f32)> = points.iter().map(|p| (p.coords.dot(&e1), p.coords.dot(&e2))).collect();
    p2.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    p2.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
    if p2.len() < 3 {
        return Vec::new();
    }
    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
    let mut lower: Vec<(f32, f32)> = Vec::new();
    for &p in &p2 {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0. {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f32, f32)> = Vec::new();
    for &p in p2.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0. {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower.into_iter().map(|(a, b)| Point3::from(e1 * a + e2 * b + n * d)).collect()
}

thread_local! {
    /// The merged coplanar polygon of a hull face (None: the face stands alone), keyed by the hull's vertex buffer and
    /// the face. Depends on the hull only.
    static MERGED: std::cell::RefCell<crate::face_normal::ByAddress<(usize, usize, usize), Option<Vec<Point3<f32>>>>> = std::cell::RefCell::default();
}

fn face(shape: &dyn Shape, dir: &Vector3<f32>) -> Option<(Vec<Point3<f32>>, Vector3<f32>, bool)> {
    let dir = Unit::try_new(*dir, 1e-9)?;
    if let Some(hull) = shape.as_convex_polyhedron() {
        let (fid, f) = hull
            .faces()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.normal.dot(&dir).total_cmp(&b.1.normal.dot(&dir)))?;
        let i1 = f.first_vertex_or_edge as usize;
        let n = f.num_vertices_or_edges as usize;
        let pts: Vec<Point3<f32>> = hull.vertices_adj_to_face()[i1..i1 + n].iter().map(|&v| hull.points()[v as usize]).collect();
        if !crate::env_flag!("LEGOPHYS_NO_COPLANAR_FACE_MERGE") {
            let key = (hull.points().as_ptr() as usize, hull.points().len(), fid);
            if let Some(found) = MERGED.with(|m| m.borrow_mut().get(&key).cloned()) {
                return Some(match found {
                    Some(poly) => {
                        let big = poly.len() > 4;
                        (poly, *f.normal, big)
                    }
                    None => (pts, *f.normal, n > 4),
                });
            }
            let keep = |poly: Option<Vec<Point3<f32>>>| MERGED.with(|m| m.borrow_mut().insert(key, poly));
            // A real flat face can be stored by parry as several separate coplanar faces: from_convex_mesh merges
            // only ADJACENT triangles within ~1.5 deg, so a pad split by tilted micro-facets stays in pieces
            // (pre-planarize CoACD SO-101 jaw pad: 40 + 36 vertex halves at the same x). This module then saw only
            // one half and the other half of the pad had no support (pile_pick: 2.7 mm creep). Merge every face
            // whose vertices all lie within the contact slop of this face's support plane (same facing) into one
            // polygon on that plane. Off: LEGOPHYS_NO_COPLANAR_FACE_MERGE.
            let nf = *f.normal;
            let d = hull.points().iter().map(|p| p.coords.dot(&nf)).fold(f32::MIN, f32::max);
            let mut merged: Vec<Point3<f32>> = Vec::new();
            let mut extra = 0;
            for g in hull.faces() {
                if g.normal.dot(&nf) <= 0. {
                    continue;
                }
                let j1 = g.first_vertex_or_edge as usize;
                let m = g.num_vertices_or_edges as usize;
                let vs = &hull.vertices_adj_to_face()[j1..j1 + m];
                if vs.iter().all(|&v| d - hull.points()[v as usize].coords.dot(&nf) <= COPLANAR_SLOP_MM) {
                    merged.extend(vs.iter().map(|&v| hull.points()[v as usize]));
                    extra += 1;
                }
            }
            if extra > 1 {
                let poly = planar_hull(&merged, &nf, d);
                if poly.len() >= 3 {
                    let big = poly.len() > 4;
                    keep(Some(poly.clone()));
                    return Some((poly, nf, big));
                }
            }
            keep(None);
        }
        return Some((pts, *f.normal, n > 4));
    }
    let mut feat = PolygonalFeature::default();
    if let Some(c) = shape.as_cuboid() {
        c.local_support_feature(&dir, &mut feat);
    } else if let Some(c) = shape.as_cylinder() {
        // Cap: parry's 4 rim points (an inscribed square, all on the true
        // rim); a side segment has 2 vertices and is rejected below.
        c.local_support_feature(&dir, &mut feat);
    } else {
        return None;
    }
    if feat.num_vertices == 2 && shape.as_cylinder().is_some() {
        // Cylinder side: parry's support segment (a true generator line of
        // the wall). Only usable as the incident feature against a full hull
        // face (edge-face case); its "normal" is the query direction.
        return Some((feat.vertices[..2].to_vec(), *dir, false));
    }
    if feat.num_vertices < 3 {
        return None;
    }
    let pts: Vec<_> = feat.vertices[..feat.num_vertices].to_vec();
    let n = (pts[1] - pts[0]).cross(&(pts[2] - pts[0]));
    let n = if n.dot(&dir) < 0. { -n } else { n };
    Some((pts, n.try_normalize(1e-12)?, false))
}

fn hull_leaf(shape: &dyn Shape) -> bool {
    shape.as_convex_polyhedron().is_some()
}

/// Clip `poly` (in the reference face plane frame) by the half-spaces inside
/// every edge of the convex reference polygon `reference` with normal `n`.
fn clip(mut poly: Vec<Point3<f32>>, reference: &[Point3<f32>], n: &Vector3<f32>) -> Vec<Point3<f32>> {
    let k = reference.len();
    // Orientation: inward side of each edge is towards the centroid.
    let c = reference.iter().fold(Vector3::zeros(), |s, p| s + p.coords) / k as f32;
    for i in 0..k {
        let (a, b) = (reference[i], reference[(i + 1) % k]);
        let mut side = n.cross(&(b - a));
        if side.dot(&(c - a.coords)) < 0. {
            side = -side;
        }
        let inside = |p: &Point3<f32>| side.dot(&(p - a));
        let mut out = Vec::with_capacity(poly.len() + 2);
        for j in 0..poly.len() {
            let (p, q) = (poly[j], poly[(j + 1) % poly.len()]);
            let (dp, dq) = (inside(&p), inside(&q));
            if dp >= 0. {
                out.push(p);
            }
            if (dp >= 0.) != (dq >= 0.) {
                let t = dp / (dp - dq);
                out.push(p + (q - p) * t);
            }
        }
        poly = out;
        if poly.is_empty() {
            break;
        }
    }
    poly
}

/// At most 4 contacts: the deepest, the farthest from it, then the points
/// maximising triangle and quad area (Box2D/Bullet-style manifold reduction).
fn reduce(pts: Vec<(Point3<f32>, f32)>, n: &Vector3<f32>) -> Vec<(Point3<f32>, f32)> {
    if pts.len() <= 4 {
        return pts;
    }
    let mut keep = Vec::with_capacity(4);
    let i0 = (0..pts.len()).min_by(|&a, &b| pts[a].1.total_cmp(&pts[b].1)).unwrap();
    keep.push(i0);
    let p0 = pts[i0].0;
    let i1 = (0..pts.len()).max_by(|&a, &b| (pts[a].0 - p0).norm_squared().total_cmp(&(pts[b].0 - p0).norm_squared())).unwrap();
    keep.push(i1);
    let p1 = pts[i1].0;
    let area = |p: &Point3<f32>, a: &Point3<f32>, b: &Point3<f32>| (a - p).cross(&(b - p)).dot(n);
    let i2 = (0..pts.len()).max_by(|&a, &b| area(&p0, &p1, &pts[a].0).abs().total_cmp(&area(&p0, &p1, &pts[b].0).abs())).unwrap();
    keep.push(i2);
    let p2 = pts[i2].0;
    // Fourth: largest area added on the side opposite p2 of the p0-p1 edge.
    let s2 = area(&p0, &p1, &p2).signum();
    let i3 = (0..pts.len())
        .filter(|i| !keep.contains(i))
        .max_by(|&a, &b| {
            let fa = -s2 * area(&p0, &p1, &pts[a].0);
            let fb = -s2 * area(&p0, &p1, &pts[b].0);
            fa.total_cmp(&fb)
        });
    if let Some(i3) = i3 {
        keep.push(i3);
    }
    keep.sort();
    keep.dedup();
    keep.into_iter().map(|i| pts[i]).collect()
}

fn leaf<'a>(shape: &'a dyn Shape, sub: u32) -> &'a dyn Shape {
    match shape.as_compound() {
        Some(c) => c.shapes()[sub as usize].1.as_ref(),
        None => shape,
    }
}

/// Box face lying on (or crossed by) a hull (s1063/s1271: 3010 wall face on a hull whose
/// touching feature is an edge/vertices, not a >4-vertex face, so the clip above never ran
/// and parry kept ONE witness that jumped between face corners each tick). When the manifold
/// normal is face-on to a box face (the face-face 0.9994 of this module), rebuild the
/// manifold from the exact flat patch (flat_patch.rs) if it gives more support.
/// Off: LEGOPHYS_NO_BOX_FACE_PATCH.
fn box_face_patch(
    s1: &dyn Shape,
    s2: &dyn Shape,
    pos12: &Isometry3<f32>,
    prediction: f32,
    m: &mut ContactManifold<(), V>,
    old: &[ContactManifold<(), V>],
) -> bool {
    let swap = match (s1.as_cuboid().is_some(), s2.as_convex_polyhedron().is_some(), s2.as_cuboid().is_some(), s1.as_convex_polyhedron().is_some()) {
        (true, true, _, _) => false,
        (_, _, true, true) => true,
        _ => return false,
    };
    let (bx, hull, pose, nb) = if swap {
        (s2.as_cuboid().unwrap(), s1, pos12.inverse(), pos12.inverse_transform_vector(&-m.local_n1))
    } else {
        (s1.as_cuboid().unwrap(), s2, *pos12, m.local_n1)
    };
    let i = nb.iamax();
    if nb[i].abs() < 0.9994 {
        return false;
    }
    let s = nb[i].signum() as f64;
    let half = bx.half_extents;
    let mut f = crate::flat_patch::D::zeros();
    f[i] = s;
    let inside = crate::flat_patch::box_face_inside(half, i);
    let crossings = crate::flat_patch::box_face_crossings(half, i);
    let region = crate::flat_patch::Region {
        f,
        off: half[i] as f64,
        points: crate::flat_patch::box_face_points(half, i, s),
        inside: &inside,
        crossings: &crossings,
    };
    let Some(pts) = crate::flat_patch::patch(&region, hull, &pose, prediction) else { return false };
    if pts.len() <= m.points.len() {
        return false;
    }
    let prev: Vec<&TrackedContact<V>> = old
        .iter()
        .filter(|o| o.subshape1 == m.subshape1 && o.subshape2 == m.subshape2)
        .flat_map(|o| o.points.iter())
        .collect();
    let mut points = Vec::with_capacity(pts.len());
    for (k, (gap, p, x)) in pts.into_iter().enumerate() {
        // p on the box face (box frame), x on the hull (box frame).
        let (pb, xb) = (Point3::from(p.cast::<f32>()), Point3::from(x.cast::<f32>()));
        let (l1, l2) = if swap {
            // box frame = leaf 2 frame; hull point x is on leaf 1, box point p on leaf 2.
            (pos12 * xb, pb)
        } else {
            (pb, pos12.inverse_transform_point(&xb))
        };
        let data = prev
            .iter()
            .filter(|o| (o.local_p1 - l1).norm() < 0.2)
            .min_by(|a, b| (a.local_p1 - l1).norm().total_cmp(&(b.local_p1 - l1).norm()))
            .map(|o| o.data)
            .unwrap_or_else(V::zeros);
        points.push(TrackedContact {
            local_p1: l1,
            local_p2: l2,
            dist: gap as f32,
            fid1: PackedFeatureId::face(2000 + k as u32),
            fid2: PackedFeatureId::face(2000 + k as u32),
            data,
        });
    }
    let fb = f.cast::<f32>();
    if swap {
        // leaf 1 = hull: n1 points hull -> box = -(box face normal), in leaf-1 frame.
        m.local_n1 = pos12 * -fb;
        m.local_n2 = fb;
    } else {
        m.local_n1 = fb;
        m.local_n2 = pos12.inverse_transform_vector(&-fb);
    }
    m.points = points;
    true
}

/// Rebuild hull-face leaf-pair manifolds from full face polygons (see module
/// docs). `old` are this pair's manifolds from the previous tick (after the
/// solver wrote their impulses), used to carry warm starts by position.
pub(crate) fn refine(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    prediction: f32,
    manifolds: &mut [ContactManifold<(), V>],
    old: &[ContactManifold<(), V>],
) {
    for m in manifolds.iter_mut() {
        // No points = no contact within the prediction distance: parry leaves local_n1 stale, so it is not a contact
        // normal and must not choose faces (it chose the 4 m table's SIDE face: a -1081.8 mm row, arm teleport).
        if m.points.is_empty() {
            continue;
        }
        let (s1, s2) = (leaf(first, m.subshape1), leaf(second, m.subshape2));
        if !(hull_leaf(s1) || hull_leaf(s2)) {
            continue;
        }
        let n1 = m.local_n1;
        if !(n1.iter().all(|x| x.is_finite()) && (n1.norm() - 1.).abs() < 1e-3) {
            continue;
        }
        let pos1 = m.subshape_pos1.unwrap_or_else(Isometry3::identity);
        let pos2 = m.subshape_pos2.unwrap_or_else(Isometry3::identity);
        // Leaf-2 frame -> leaf-1 frame.
        let pos12 = pos1.inv_mul(&(relative * pos2));
        if !crate::env_flag!("LEGOPHYS_NO_BOX_FACE_PATCH") && box_face_patch(s1, s2, &pos12, prediction, m, old) {
            continue;
        }
        let Some((f1, fn1, big1)) = face(s1, &n1) else { continue };
        let Some((f2l, fn2l, big2)) = face(s2, &(pos12.inverse_transform_vector(&-n1))) else { continue };
        if !(big1 || big2) {
            continue;
        }
        let f2: Vec<Point3<f32>> = f2l.iter().map(|p| pos12 * p).collect();
        let fn2 = pos12 * fn2l;
        // Face-face: both faces opposed along the normal and parallel to
        // each other within ~2 degrees. Edge-face (0.6.11, s3_b118): the
        // manifold normal is a >4-vertex hull face's normal (within ~2 deg)
        // but the other leaf touches it with a tilted face, i.e. along an
        // edge; parry clips that edge against the 4-vertex sliver and keeps
        // one endpoint (7567 wall edge on 30321 glass: 1 row where Rapier has
        // 3, 33 mm apart). Then the full hull face is the reference and the
        // other leaf's support polygon is clipped against it; only points
        // within the prediction distance (the touching edge) are kept.
        // LEGOPHYS_NO_EDGE_FACE_CLIP disables the edge-face case.
        let parallel = fn1.dot(&n1) >= 0.95 && fn2.dot(&-n1) >= 0.95 && fn1.dot(&-fn2) >= 0.9994;
        let (seg1, seg2) = (f1.len() == 2, f2.len() == 2);
        // A cylinder lying on its wall touches along a generator segment
        // (s745: 30374 bar on 3865's hull face). parry clips that segment
        // against the 4-vertex sliver and keeps one endpoint; the bar
        // teeters end to end and sinks 1.6 mm. The segment is always the
        // incident feature and the full hull face the reference.
        let (parallel, edge_ref) = if seg1 && seg2 {
            continue;
        } else if seg2 {
            if !(big1 && fn1.dot(&n1) >= 0.9994) || crate::env_flag!("LEGOPHYS_NO_EDGE_FACE_CLIP") {
                continue;
            }
            (false, Some(true))
        } else if seg1 {
            if !(big2 && fn2.dot(&-n1) >= 0.9994) || crate::env_flag!("LEGOPHYS_NO_EDGE_FACE_CLIP") {
                continue;
            }
            (false, Some(false))
        } else {
            (parallel, None)
        };
        let edge_ref = if edge_ref.is_some() || parallel || crate::env_flag!("LEGOPHYS_NO_EDGE_FACE_CLIP") {
            edge_ref
        } else if big1 && fn1.dot(&n1) >= 0.9994 {
            Some(true)
        } else if big2 && fn2.dot(&-n1) >= 0.9994 {
            Some(false)
        } else {
            None
        };
        if !parallel && edge_ref.is_none() {
            continue;
        }
        // Reference: the face best aligned with the manifold normal (the big
        // hull face in the edge-face case).
        let ref1 = edge_ref.unwrap_or(fn1.dot(&n1) >= fn2.dot(&-n1));
        let (rf, rn, inc) = if ref1 { (&f1, fn1, &f2) } else { (&f2, fn2, &f1) };
        let mut clipped = clip(inc.clone(), rf, &rn);
        // A clipped 2-point (segment) polygon repeats its endpoints.
        let mut uniq: Vec<Point3<f32>> = Vec::with_capacity(clipped.len());
        for p in clipped.drain(..) {
            if !uniq.iter().any(|u| (u - p).norm_squared() < 1e-8) {
                uniq.push(p);
            }
        }
        let clipped = uniq;
        // Signed distance of each incident point from the reference plane.
        let pts: Vec<(Point3<f32>, f32)> =
            clipped.into_iter().map(|p| (p, (p - rf[0]).dot(&rn))).filter(|(_, d)| *d <= prediction).collect();
        if pts.is_empty() {
            continue;
        }
        let pts = reduce(pts, &rn);
        // Only ever add support: keep parry's manifold unless the full face
        // gives more contacts than the truncated feature did.
        if pts.len() <= m.points.len() {
            continue;
        }
        let prev: Vec<&TrackedContact<V>> = old
            .iter()
            .filter(|o| o.subshape1 == m.subshape1 && o.subshape2 == m.subshape2)
            .flat_map(|o| o.points.iter())
            .collect();
        let mut points = Vec::with_capacity(pts.len());
        for (k, (p, d)) in pts.into_iter().enumerate() {
            // Contact on each leaf: the incident point and its projection on
            // the reference plane; dist along n1 (negative = penetration).
            let on_ref = p - rn * d;
            let (p1, p2) = if ref1 { (on_ref, p) } else { (p, on_ref) };
            let data = prev
                .iter()
                .filter(|o| (o.local_p1 - p1).norm() < 0.2)
                .min_by(|a, b| (a.local_p1 - p1).norm().total_cmp(&(b.local_p1 - p1).norm()))
                .map(|o| o.data)
                .unwrap_or_else(V::zeros);
            points.push(TrackedContact {
                local_p1: p1,
                local_p2: pos12.inverse_transform_point(&p2),
                dist: d,
                fid1: PackedFeatureId::face(1000 + k as u32),
                fid2: PackedFeatureId::face(1000 + k as u32),
                data,
            });
        }
        let n = if ref1 { rn } else { -rn };
        if crate::env_flag!("LEGOPHYS_DIAG_FACE_CLIP_LOG") {
            eprintln!(
                "FACE_CLIP sub ({}, {}) ref1 {} parry {} pts min dist {:.4} -> {} pts min dist {:.4}; n1 {:?} -> {:?}",
                m.subshape1, m.subshape2, ref1, m.points.len(),
                m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min),
                points.len(), points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min),
                m.local_n1.as_slice(), n.as_slice()
            );
        }
        m.local_n1 = n;
        m.local_n2 = pos12.inverse_transform_vector(&-n);
        m.points = points;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
    use rapier3d::parry::shape::SharedShape;

    #[test]
    fn a_hull_at_a_freed_hulls_address_gets_its_own_faces() {
        // Blocks that share their bottom, their normals and their vertex count, and differ in height only.
        let (mut addresses, mut repeats) = (std::collections::HashSet::new(), 0);
        for k in 0..64 {
            let height = 5. + 0.1 * k as f32;
            let corners: Vec<_> = (0..8).map(|i| Point3::new([-4., 4.][i & 1], [-4., 4.][i >> 1 & 1], [0., height][i >> 2])).collect();
            let hull = crate::face_normal::convex_hull(&corners).unwrap();
            repeats += usize::from(!addresses.insert(hull.as_convex_polyhedron().unwrap().points().as_ptr() as usize));
            let planes = crate::face_normal::faces(hull.as_ref()).unwrap();
            let top = planes.iter().find(|p| p.0.z > 0.9).unwrap();
            assert!((top.1 - height).abs() < 1e-5, "block {k}: face plane at {} instead of {height}", top.1);
            let (polygon, ..) = face(hull.as_ref(), &Vector3::z()).unwrap();
            assert!(polygon.iter().all(|p| (p.z - height).abs() < 1e-5), "block {k}: face {polygon:?} instead of height {height}");
        }
        assert!(repeats > 0, "no address was used twice, so this showed nothing");
    }

    /// Serialises tests that read or set the LEGOPHYS_NO_EDGE_FACE_CLIP
    /// process environment (cargo runs tests in parallel threads).
    /// SCAN (ignored): CATALOG_SCAN=<dir> walks catalog part JSONs (dedup by part_id) and lists every convex_hull
    /// leaf whose support faces parry stores as >1 coplanar (within COPLANAR_SLOP_MM) same-facing piece.
    #[test]
    #[ignore]
    fn scan_catalog_coplanar_split_faces() {
        fn walk(p: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            if p.is_dir() {
                for e in std::fs::read_dir(p).unwrap() { walk(&e.unwrap().path(), out); }
            } else if p.extension().is_some_and(|e| e == "json") { out.push(p.to_path_buf()); }
        }
        let mut files = Vec::new();
        walk(std::path::Path::new(&std::env::var("CATALOG_SCAN").unwrap()), &mut files);
        let mut seen = std::collections::HashSet::new();
        let (mut parts, mut leaves, mut split) = (0, 0, 0);
        for f in files {
            let Ok(doc) = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&f).unwrap()) else { continue };
            let Some(id) = doc["part_id"].as_str() else { continue };
            let Some(shapes) = doc["shapes"].as_array() else { continue };
            if !seen.insert(id.to_string()) { continue; }
            parts += 1;
            for (li, s) in shapes.iter().enumerate() {
                if s["kind"] != "convex_hull" { continue; }
                leaves += 1;
                let pts: Vec<Point3<f32>> = s["vertices_m"].as_array().unwrap().iter()
                    .map(|v| Point3::new(v[0].as_f64().unwrap() as f32 * 1e3, v[1].as_f64().unwrap() as f32 * 1e3,
                                         v[2].as_f64().unwrap() as f32 * 1e3)).collect();
                let Some(hull) = SharedShape::convex_hull(&pts) else { continue };
                let ch = hull.as_convex_polyhedron().unwrap();
                let faces = ch.faces();
                let mut done = vec![false; faces.len()];
                for (i, f) in faces.iter().enumerate() {
                    if done[i] { continue; }
                    let nf = *f.normal;
                    let d = ch.points().iter().map(|p| p.coords.dot(&nf)).fold(f32::MIN, f32::max);
                    let members: Vec<usize> = faces.iter().enumerate().filter(|(_, g)| {
                        let j1 = g.first_vertex_or_edge as usize;
                        g.normal.dot(&nf) > 0. && ch.vertices_adj_to_face()[j1..j1 + g.num_vertices_or_edges as usize]
                            .iter().all(|&v| d - ch.points()[v as usize].coords.dot(&nf) <= COPLANAR_SLOP_MM)
                    }).map(|(j, _)| j).collect();
                    if members.len() > 1 {
                        for &j in &members { done[j] = true; }
                        let nv: Vec<u32> = members.iter().map(|&j| faces[j].num_vertices_or_edges).collect();
                        let tilt = members.iter().map(|&j| faces[j].normal.dot(&nf).min(1.).acos().to_degrees()).fold(0f32, f32::max);
                        split += 1;
                        println!("SPLIT {id} leaf {li} n {:.3?} pieces {nv:?} max_tilt_deg {tilt:.3}", nf.as_slice());
                    }
                }
            }
        }
        println!("SUMMARY parts {parts} hull_leaves {leaves} split_faces {split}");
    }

    static EDGE_ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The pre-planarize CoACD SO-101 jaw leaf (fixture, link 4 leaf 8) whose +x pad face parry stores as TWO
    /// coplanar faces (40 + 36 vertices, both at x = -7.9 mm; not adjacent so parry's 1.5 deg pairwise merge never
    /// joins them). face(+x) must return one polygon covering both halves; without the merge it returned only the
    /// 40-vertex half and the other half of the pad had no support (pile_pick creep 2.7 mm, 1419 normal flips).
    #[test]
    fn coplanar_split_jaw_pad_is_one_face() {
        let doc: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/jaw_leaf_v1_fragmented.json")).unwrap();
        let pts: Vec<Point3<f32>> = doc["vertices"].as_array().unwrap().iter()
            .map(|v| Point3::new(v[0].as_f64().unwrap() as f32 * 1e3, v[1].as_f64().unwrap() as f32 * 1e3,
                                 v[2].as_f64().unwrap() as f32 * 1e3)).collect();
        let hull = SharedShape::convex_hull(&pts).unwrap();
        let ch = hull.as_convex_polyhedron().unwrap();
        let x = Vector3::x();
        let flat: Vec<Vec<Point3<f32>>> = ch.faces().iter().filter(|f| f.normal.dot(&x) > 1. - 1e-6).map(|f| {
            let i1 = f.first_vertex_or_edge as usize;
            ch.vertices_adj_to_face()[i1..i1 + f.num_vertices_or_edges as usize].iter()
                .map(|&v| ch.points()[v as usize]).collect()
        }).collect();
        assert!(flat.len() >= 2, "fixture must keep the pad split in parry ({} +x faces)", flat.len());
        let (poly, n, big) = face(hull.as_ref(), &x).unwrap();
        assert!(big && n.dot(&x) > 0.9999, "pad must be one big face, normal {n:?}");
        // every vertex of every coplanar piece lies inside (or on) the returned polygon, in the y-z plane
        let m = poly.len();
        let orient: f32 = (0..m).map(|i| { let (a, b) = (poly[i], poly[(i + 1) % m]); a.y * b.z - b.y * a.z }).sum();
        for p in flat.iter().flatten() {
            for i in 0..m {
                let (a, b) = (poly[i], poly[(i + 1) % m]);
                let cross = (b.y - a.y) * (p.z - a.z) - (b.z - a.z) * (p.y - a.y);
                let len = ((b.y - a.y).powi(2) + (b.z - a.z).powi(2)).sqrt();
                assert!(cross * orient.signum() >= -COPLANAR_SLOP_MM * len, "pad vertex {p:?} outside face polygon");
            }
        }
    }

    /// A 12-gon hull plate (radius 30, 2 thick) under a 40 x 6 box resting
    /// 0.05 deep across it: full-face clipping must give support at both
    /// ends of the box, not one corner point.
    #[test]
    fn box_face_on_a_hull_ridge_gets_both_ridge_ends() {
        // s1063 geometry (3010p0d wall slab, half 16 x 0.8 x 4.8 mm, vs the neighbour's thin hull
        // slab whose filleted long edge crosses the box's y = -0.8 face; hull vertices in the box
        // frame). parry kept ONE witness that jumped between face corners each tick; the patch
        // must hold the crossing at both ends of the box face.
        let v: Vec<Point3<f32>> = [
            [26.23759, -1.01502, -47.0176], [26.79573, -1.28146, -47.10262], [27.31372, -1.59576, -46.95211], [132.74477, -73.86857, 12.08665],
            [133.14379, -74.18287, 12.44964], [133.36297, -74.44928, 12.96994], [133.36913, -74.62732, 13.56827], [133.16114, -74.68979, 14.15359],
            [72.18793, -74.68515, 123.04485], [71.7976, -74.62263, 123.52806], [71.28427, -74.44455, 123.83549], [70.72614, -74.17812, 123.92051],
            [70.20814, -73.86381, 123.77], [-35.22291, -1.591, 64.73124], [-35.62192, -1.2767, 64.36825], [-35.84111, -1.01029, 63.84795],
            [-35.84727, -0.83226, 63.24963], [-35.63928, -0.76978, 62.6643], [25.33393, -0.77442, -46.22696], [25.72426, -0.83695, -46.71017],
            [25.52098, -2.38815, -47.4188], [26.07911, -2.65459, -47.50383], [26.5971, -2.9689, -47.35331], [132.02816, -75.2417, 11.68545],
            [132.42717, -75.556, 12.04844], [132.64636, -75.82241, 12.56874], [132.65251, -76.00045, 13.16706], [132.44453, -76.06293, 13.75238],
            [71.47132, -76.05828, 122.64365], [71.08098, -75.99576, 123.12686], [70.56765, -75.81769, 123.43428], [70.00952, -75.55125, 123.51931],
            [69.49153, -75.23694, 123.36879], [-35.93952, -2.96414, 64.33003], [-36.33854, -2.64984, 63.96704], [-36.55772, -2.38343, 63.44674],
            [-36.56388, -2.20539, 62.84842], [-36.35589, -2.14291, 62.2631], [24.61732, -2.14756, -46.62817], [25.00765, -2.21008, -47.11138],
        ].iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
        let hull = SharedShape::convex_hull(&v).unwrap();
        let boxs = SharedShape::cuboid(16., 0.8, 4.8);
        let rel = Isometry3::identity();
        let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
        let mut ws = None;
        DefaultQueryDispatcher.contact_manifolds(&rel, boxs.as_ref(), hull.as_ref(), 0.02, &mut manifolds, &mut ws).unwrap();
        refine(boxs.as_ref(), hull.as_ref(), &rel, 0.02, &mut manifolds, &[]);
        let p: Vec<_> = manifolds.iter().filter(|m| m.local_n1.y < -0.99).flat_map(|m| m.points.iter()).collect();
        assert!(p.len() >= 2, "rows {}", p.len());
        let zs: Vec<f32> = p.iter().map(|c| c.local_p1.z).collect();
        let span = zs.iter().cloned().fold(f32::MIN, f32::max) - zs.iter().cloned().fold(f32::MAX, f32::min);
        // the crossing runs across the whole 9.6 mm face height
        assert!(span > 9.5, "span {span}");
        for c in &p {
            assert!(c.local_p1.y.abs() - 0.8 < 1e-4 && c.dist < 0.02, "row {:?} {}", c.local_p1, c.dist);
        }
    }

    /// A manifold parry returns with NO points (leaves beyond the prediction distance) carries no contact normal:
    /// its local_n1 is stale. refine used it anyway: SO-101 jaw hull above the 4 m table cuboid, stale n1 = the pad's
    /// +x face normal -> reference = pad, incident = the table's -x SIDE face 2 m away -> one row at -1081.8 mm, the
    /// arm projection teleported the joints (push_pile_v4_0001 ramp, t 2.776). Here: a 12-gon plate 0.5 mm above a
    /// 4 m slab (beyond the 0.02 prediction), stale n1 = the plate's big +z face: refine must add nothing.
    #[test]
    fn refine_ignores_an_empty_manifold_with_a_stale_normal() {
        let mut pts = Vec::new();
        for z in [-1f32, 1.] {
            for i in 0..12 {
                let a = i as f32 / 12. * std::f32::consts::TAU;
                pts.push(Point3::new(30. * a.cos(), 30. * a.sin(), z));
            }
        }
        let hull = SharedShape::convex_hull(&pts).unwrap();
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let rel = Isometry3::translation(0., 0., -1. - 0.5 - 10.);          // slab top 0.5 mm below the plate
        let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
        let mut ws = None;
        DefaultQueryDispatcher.contact_manifolds(&rel, hull.as_ref(), table.as_ref(), 0.02, &mut manifolds, &mut ws).unwrap();
        if manifolds.is_empty() {
            manifolds.push(ContactManifold::with_data(0, 0, ()));
        }
        for m in manifolds.iter_mut() {
            m.points.clear();                                                // as parry returned it at t 2.776
            m.local_n1 = Vector3::z();                                       // stale: away from the slab
            m.local_n2 = -Vector3::z();
        }
        refine(hull.as_ref(), table.as_ref(), &rel, 0.02, &mut manifolds, &[]);
        let p: Vec<f32> = manifolds.iter().flat_map(|m| m.points.iter().map(|c| c.dist)).collect();
        assert!(p.is_empty(), "refine invented rows from a stale normal: dists {p:?}");
    }

    #[test]
    fn many_vertex_hull_face_supports_box_at_both_ends() {
        let mut pts = Vec::new();
        for z in [-1f32, 1.] {
            for i in 0..12 {
                let a = i as f32 / 12. * std::f32::consts::TAU;
                pts.push(Point3::new(30. * a.cos(), 30. * a.sin(), z));
            }
        }
        let hull = SharedShape::convex_hull(&pts).unwrap();
        let top = hull.as_convex_polyhedron().unwrap().faces().iter().filter(|f| f.normal.z > 0.99).map(|f| f.num_vertices_or_edges).max();
        assert!(top.unwrap_or(0) > 4, "test hull's top face should have >4 vertices: {top:?}");
        let boxs = SharedShape::cuboid(20., 3., 1.);
        let rel = Isometry3::translation(0., 0., 2. - 0.05);
        let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
        let mut ws = None;
        DefaultQueryDispatcher
            .contact_manifolds(&rel, hull.as_ref(), boxs.as_ref(), 0.02, &mut manifolds, &mut ws)
            .unwrap();
        refine(hull.as_ref(), boxs.as_ref(), &rel, 0.02, &mut manifolds, &[]);
        let p: Vec<_> = manifolds.iter().flat_map(|m| m.points.iter()).collect();
        assert!(p.len() >= 3, "rows {}", p.len());
        let xs: Vec<f32> = p.iter().map(|c| c.local_p1.x).collect();
        let span = xs.iter().cloned().fold(f32::MIN, f32::max) - xs.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span > 39., "support span {span} (box is 40 long)");
        for c in &p {
            assert!((c.dist + 0.05).abs() < 1e-3, "depth {}", c.dist);
        }
    }

    /// s637 (u9386 base disc on 3497's hull face): a flat r 5.33 disc
    /// resting 0.05 deep, off-centre, on a 12-gon hull face. parry clips its
    /// cap square against the 4-vertex hull sliver and keeps one rim point;
    /// the disc pivots about it and sinks 1.6 mm through the plate. The full
    /// face must support the cap at >= 3 rim points spanning the disc.
    #[test]
    fn many_vertex_hull_face_supports_cylinder_cap() {
        let mut pts = Vec::new();
        for z in [-1f32, 1.] {
            for i in 0..12 {
                let a = i as f32 / 12. * std::f32::consts::TAU;
                pts.push(Point3::new(30. * a.cos(), 30. * a.sin(), z));
            }
        }
        let hull = SharedShape::convex_hull(&pts).unwrap();
        // parry cylinders are y-axis: rotate the axis onto +z.
        let disc = SharedShape::cylinder(0.8, 5.33);
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::FRAC_PI_2);
        let rel = Isometry3::from_parts(rapier3d::na::Translation3::new(12., -7., 1. + 0.8 - 0.05), rot);
        let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
        DefaultQueryDispatcher
            .contact_manifolds(&rel, hull.as_ref(), disc.as_ref(), 0.02, &mut manifolds, &mut None)
            .unwrap();
        let before: usize = manifolds.iter().map(|m| m.points.len()).sum();
        refine(hull.as_ref(), disc.as_ref(), &rel, 0.02, &mut manifolds, &[]);
        let p: Vec<_> = manifolds.iter().flat_map(|m| m.points.iter()).collect();
        assert!(p.len() >= 3, "rows {} (parry {before})", p.len());
        for c in &p {
            assert!((c.dist + 0.05).abs() < 1e-3, "depth {}", c.dist);
            let r = ((c.local_p1.x - 12.).powi(2) + (c.local_p1.y + 7.).powi(2)).sqrt();
            assert!((r - 5.33).abs() < 1e-3, "witness off the rim: r {r}");
        }
    }

    /// s745: a 32 mm bar (cylinder r 1.6) lying on its wall 0.05 deep on a
    /// 12-gon hull face. parry keeps one endpoint of the wall line; the full
    /// face must support the line at both ends.
    #[test]
    fn many_vertex_hull_face_supports_lying_cylinder_at_both_ends() {
        let _env = EDGE_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let mut pts = Vec::new();
        for z in [-1f32, 1.] {
            for i in 0..12 {
                let a = i as f32 / 12. * std::f32::consts::TAU;
                pts.push(Point3::new(30. * a.cos(), 30. * a.sin(), z));
            }
        }
        let hull = SharedShape::convex_hull(&pts).unwrap();
        let bar = SharedShape::cylinder(16., 1.6);
        // parry cylinder axis Y; lay it along X.
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f32::consts::FRAC_PI_2);
        let rel = Isometry3::from_parts(rapier3d::na::Translation3::new(3., 5., 1. + 1.6 - 0.05), rot);
        let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&rel, hull.as_ref(), bar.as_ref(), 0.02, &mut manifolds, &mut None).unwrap();
        let before: usize = manifolds.iter().map(|m| m.points.len()).sum();
        refine(hull.as_ref(), bar.as_ref(), &rel, 0.02, &mut manifolds, &[]);
        let p: Vec<_> = manifolds.iter().flat_map(|m| m.points.iter()).collect();
        assert!(p.len() >= 2, "rows {} (parry {before})", p.len());
        let xs: Vec<f32> = p.iter().map(|c| c.local_p1.x).collect();
        let span = xs.iter().cloned().fold(f32::MIN, f32::max) - xs.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span > 31., "support span {span} (bar is 32 long)");
        for c in &p {
            assert!((c.dist + 0.05).abs() < 1e-3, "depth {}", c.dist);
        }
    }

    /// Edge-face (s3_b118): a 40 long box rolled 30 deg about its long axis
    /// rests on one long edge 0.05 deep on a 12-gon hull face. The full
    /// face must support the edge at both ends (parry: one endpoint).
    #[test]
    fn many_vertex_hull_face_supports_box_edge_at_both_ends() {
        let _env = EDGE_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let mut pts = Vec::new();
        for z in [-1f32, 1.] {
            for i in 0..12 {
                let a = i as f32 / 12. * std::f32::consts::TAU;
                pts.push(Point3::new(30. * a.cos(), 30. * a.sin(), z));
            }
        }
        let hull = SharedShape::convex_hull(&pts).unwrap();
        let boxs = SharedShape::cuboid(20., 3., 1.);
        let roll = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * 30f32.to_radians());
        // Lowest box edge (y = +-3, z = -1 rolled) at z = 1 - 0.05.
        let low = (roll * Vector3::new(0., -3., -1.)).z.min((roll * Vector3::new(0., 3., -1.)).z);
        let rel = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., 1. - 0.05 - low), roll);
        let run = |off: bool| {
            if off {
                std::env::set_var("LEGOPHYS_NO_EDGE_FACE_CLIP", "1");
            } else {
                std::env::remove_var("LEGOPHYS_NO_EDGE_FACE_CLIP");
            }
            let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
            let mut ws = None;
            DefaultQueryDispatcher
                .contact_manifolds(&rel, hull.as_ref(), boxs.as_ref(), 0.02, &mut manifolds, &mut ws)
                .unwrap();
            refine(hull.as_ref(), boxs.as_ref(), &rel, 0.02, &mut manifolds, &[]);
            std::env::remove_var("LEGOPHYS_NO_EDGE_FACE_CLIP");
            manifolds.iter().flat_map(|m| m.points.iter().map(|c| (c.local_p1, c.dist))).collect::<Vec<_>>()
        };
        let span = |p: &[(Point3<f32>, f32)]| {
            let xs: Vec<f32> = p.iter().map(|c| c.0.x).collect();
            xs.iter().cloned().fold(f32::MIN, f32::max) - xs.iter().cloned().fold(f32::MAX, f32::min)
        };
        let on = run(false);
        assert!(on.len() >= 2 && span(&on) > 39., "rows {} span {}", on.len(), span(&on));
        for c in &on {
            assert!((c.1 + 0.05).abs() < 1e-3, "depth {}", c.1);
        }
        let off = run(true);
        assert!(off.len() < 2 || span(&off) < 39., "parry alone already spans the edge: {} rows", off.len());
    }
}
