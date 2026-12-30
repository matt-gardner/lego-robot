//! Exact face-normal contacts for a convex leaf on a planar face (FN1).
//!
//! parry's GJK/EPA returns a degenerate normal at near-zero distance: a
//! 30374 bar (cylinder side) rolling on the table cuboid gets single-point
//! manifolds with normals 12, 23 and 64 degrees off the table normal at gaps
//! of 1e-7 to 2e-8 mm (fasttests rolling_resistance_bar_30374_law, ticks
//! 152/170/211 at 136 sweeps). Each one kicks the bar (omega_x -0.76 rad/s,
//! v_z -15 mm/s at tick 170), and the trajectory is chaotic from there on.
//!
//! The face side of such a contact has a closed form. Scope: a solid
//! (non-annular) cylinder lying with its SIDE on a cuboid/convex-hull face
//! (|axis . n| <= SIDE); caps are cap_contact's, polyhedral pairs keep
//! parry + face_clip (a broader v1 regressed box/stud/hull scenes). Over the
//! face candidates, the cylinder's support along -n gives the gap n.s - d. The contact face is the one of largest
//! gap (SAT over face normals of both leaves). When that gap is within
//! [-SHALLOW, band] and the support's foot lies inside the face, the face
//! normal IS the contact normal: the partner lies entirely on the outer side
//! of the plane at height >= gap, so its distance is exactly gap. The
//! manifold is then rebuilt with that normal and the partner's support
//! points along -n tilted by EPS towards +-u, +-v (line/patch extremes:
//! cylinder side -> both ends, box -> corners). A tilted support is kept
//! (at its own gap, if within the band: speculative) only when it is a patch
//! extreme, i.e. the same point at twice the tilt; supports sliding with the
//! tilt are a curved surface's own line and dropped. Edges, vertices, deep
//! and non-face contacts keep parry's manifold. Off: LEGOPHYS_NO_FACE_NORMAL=1.
use rapier3d::na::{Isometry3, Point3, Unit, Vector3};
use rapier3d::parry::query::{ContactManifold, TrackedContact};
use rapier3d::parry::shape::{PackedFeatureId, Shape, SharedShape};

/// Deepest penetration handled here (mm); deeper contacts stay with parry/D1.
pub(crate) const SHALLOW: f32 = 0.02;
/// Inside-face margin (mm), as cap_contact.
pub(crate) const INSIDE: f32 = 1e-4;
const EPS: f32 = 0.05;
/// A cylinder lies on the face (side contact) when |axis . n| is below this
/// (0.06 deg); tilted cylinders touch with a cap rim (cap_contact / parry).
pub(crate) const SIDE: f32 = 1e-3;
const MERGE: f32 = 0.01;

pub(crate) fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::env_on("LEGOPHYS_NO_FACE_NORMAL"))
}

pub(crate) type Planes = std::rc::Rc<Vec<(Vector3<f32>, f32, usize)>>;

/// Hulls built by this process so far. Whatever is remembered under a hull's address (`ByAddress`) is forgotten when
/// this changes: a freed hull's address can be given to another one, and similar bricks share vertices and normals.
static HULLS_BUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Forget everything remembered by address, on every thread. For shapes that come to life other than by `convex_hull`.
pub(crate) fn hulls_built() {
    HULLS_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The way every world makes its hulls.
pub(crate) fn convex_hull(points: &[Point3<f32>]) -> Option<SharedShape> {
    let hull = SharedShape::convex_hull(points);
    hulls_built();
    hull
}

/// Facts about hulls, keyed by the address of their vertices; empty again once any hull has been built.
pub(crate) struct ByAddress<K, T> {
    built: u64,
    facts: std::collections::HashMap<K, T>,
}

impl<K, T> Default for ByAddress<K, T> {
    fn default() -> Self {
        Self { built: 0, facts: Default::default() }
    }
}

impl<K: std::hash::Hash + Eq, T> ByAddress<K, T> {
    pub fn get(&mut self, key: &K) -> Option<&T> {
        let built = HULLS_BUILT.load(std::sync::atomic::Ordering::Relaxed);
        if self.built != built || self.facts.len() > 4096 {
            self.facts.clear();
            self.built = built;
        }
        self.facts.get(key)
    }
    /// To change what is remembered; call after `get` as well.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut T> {
        self.facts.get_mut(key)
    }
    /// Call after `get`, which decides whether older facts still hold.
    pub fn insert(&mut self, key: K, fact: T) {
        self.facts.insert(key, fact);
    }
}

thread_local! {
    /// Face planes of convex hulls, keyed by the hull's vertex buffer.
    static PLANES: std::cell::RefCell<ByAddress<(usize, usize), Planes>> = std::cell::RefCell::default();
}

/// Face planes (outward unit normal, offset d, index) of a planar-faced leaf.
pub(crate) fn faces(shape: &dyn Shape) -> Option<Planes> {
    if let Some(c) = shape.as_cuboid() {
        let mut v = Vec::new();
        for i in 0..3 {
            for s in [-1f32, 1.] {
                let mut n = Vector3::zeros();
                n[i] = s;
                v.push((n, c.half_extents[i], v.len()));
            }
        }
        Some(v.into())
    } else if let Some(h) = shape.as_convex_polyhedron() {
        let points = h.points();
        let key = (points.as_ptr() as usize, points.len());
        PLANES.with(|cache| {
            let mut cache = cache.borrow_mut();
            if let Some(planes) = cache.get(&key) {
                return Some(planes.clone());
            }
            let planes: Planes = std::rc::Rc::new(h.faces().iter().enumerate().map(|(k, f)| {
                let p = points[h.vertices_adj_to_face()[f.first_vertex_or_edge as usize] as usize];
                (f.normal.into_inner(), f.normal.dot(&p.coords), k)
            }).collect());
            cache.insert(key, planes.clone());
            Some(planes)
        })
    } else {
        None
    }
}

/// Is the foot `q` (on face `k`'s plane) inside that face by INSIDE?
pub(crate) fn in_face(shape: &dyn Shape, k: usize, q: &Point3<f32>) -> bool {
    if let Some(c) = shape.as_cuboid() {
        let axis = k / 2;
        (0..3).all(|j| j == axis || q[j].abs() <= c.half_extents[j] - INSIDE)
    } else if let Some(h) = shape.as_convex_polyhedron() {
        let me = h.faces()[k].normal;
        h.faces().iter().enumerate().all(|(j, f)| {
            if j == k || f.normal.dot(&me) > 1. - 1e-6 {
                return true;
            }
            let p = h.points()[h.vertices_adj_to_face()[f.first_vertex_or_edge as usize] as usize];
            f.normal.dot(&(q - p)) <= -INSIDE
        })
    } else {
        false
    }
}

fn leaf(shape: &dyn Shape, index: u32) -> Option<&dyn Shape> {
    match shape.as_compound() {
        Some(c) => c.shapes().get(index as usize).map(|s| s.1.as_ref()),
        None => (index == 0).then_some(shape),
    }
}

/// Face-side contact of `other` (pose `pos` in the face leaf's frame):
/// (normal, gap, [(gap, foot on face, point on other in other's frame)]).
pub(crate) struct FaceHit {
    pub n: Vector3<f32>,
    pub gap: f32,
    pub points: Vec<(f32, Point3<f32>, Point3<f32>)>,
}

fn face_side(face: &dyn Shape, other: &dyn Shape, pos: &Isometry3<f32>) -> Option<(f32, usize, Vector3<f32>)> {
    let sm = crate::hull_support::support_map(other)?;
    let fs = faces(face)?;
    let support = |dir: &Vector3<f32>| pos * sm.local_support_point(&pos.inverse_transform_vector(dir));
    if fs.len() <= 6 {
        return fs.iter()
            .map(|(n, d, k)| (n.dot(&support(&-n).coords) - d, *k, *n))
            .max_by(|a, b| a.0.total_cmp(&b.0));
    }
    // Same result as the exhaustive maximum (last one on ties). A face's value is the smallest n.x - d over `other`,
    // so any point of `other` bounds it from above: faces whose bound is below the best value found (slack for f32
    // rounding) need no support query. Jaw hulls have thousands of faces and two or three candidates.
    const SLACK: f32 = 1e-2;
    let mut points = vec![support(&Vector3::x())];
    let guess = fs.iter().max_by(|a, b| {
        (a.0.dot(&points[0].coords) - a.1).total_cmp(&(b.0.dot(&points[0].coords) - b.1))
    })?;
    points.push(support(&-guess.0));
    let floor = guess.0.dot(&points[1].coords) - guess.1;
    let mut best: Option<(f32, usize, Vector3<f32>)> = None;
    for (n, d, k) in fs.iter() {
        let limit = best.map_or(floor, |b| b.0.max(floor)) - SLACK;
        if points.iter().any(|p| n.dot(&p.coords) - d < limit) {
            continue;
        }
        let point = support(&-n);
        let value = n.dot(&point.coords) - d;
        if best.is_none_or(|b| value.total_cmp(&b.0).is_ge()) {
            best = Some((value, *k, *n));
            if points.len() < 6 {
                points.push(point);
            }
        }
    }
    best
}

/// Exact face contact of `other` on `face` (frames as `face_side`), or None
/// when the contact is not a shallow support-over-face-interior case.
pub(crate) fn face_contact(face: &dyn Shape, other: &dyn Shape, pos: &Isometry3<f32>, band: f32) -> Option<FaceHit> {
    let (gap, k, n) = face_side(face, other, pos)?;
    if !(gap >= -SHALLOW && gap <= band) {
        return None;
    }
    let sm = other.as_support_map()?;
    let d = faces(face)?[k].1;
    // Tangent basis: along a cylinder's axis when there is one (its line
    // contact ends are then the +-u extremes), else arbitrary.
    let axis = other.as_cylinder().map(|_| pos.rotation * Vector3::y()).map(|a| a - n * n.dot(&a)).filter(|a| a.norm() > 1e-3);
    let u = match axis {
        Some(a) => a.normalize(),
        None => Unit::new_normalize(if n.x.abs() < 0.9 { n.cross(&Vector3::x()) } else { n.cross(&Vector3::y()) }).into_inner(),
    };
    let v = n.cross(&u);
    let mut points: Vec<(f32, Point3<f32>, Point3<f32>)> = Vec::new();
    for t in [Vector3::zeros(), u, -u, v, -v] {
        let dir = -n + t * EPS;
        let q_other = sm.local_support_point(&pos.inverse_transform_vector(&dir));
        let s = pos * q_other;
        let g = n.dot(&s.coords) - d;
        let foot = s - n * g;
        if t != Vector3::zeros() {
            // A patch extreme (line end, corner) is the same point at twice
            // the tilt; a support that slides with the tilt is a curved
            // surface's own deepest line and adds nothing.
            let q2 = sm.local_support_point(&pos.inverse_transform_vector(&(-n + t * (2. * EPS))));
            if (q2 - q_other).norm() > 1e-4 || g > band {
                continue;
            }
        }
        if !in_face(face, k, &foot) {
            // Part of the support patch overhangs the face boundary: an
            // edge-clipped patch, parry's (and face_clip's) territory.
            return None;
        }
        if points.iter().any(|p| (p.1 - foot).norm() < MERGE) {
            continue;
        }
        points.push((g, foot, q_other));
    }
    // The deepest point itself must be over the face interior.
    if points.first().map_or(true, |p| p.0 > gap + 1e-6) {
        return None;
    }
    Some(FaceHit { n, gap, points })
}

fn survey() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env_on("LEGOPHYS_DIAG_FN_SURVEY"))
}

/// DIAG survey (LEGOPHYS_DIAG_FN_SURVEY): for every manifold whose deepest
/// parry point is within 1 um, compare parry's normal with the exact face
/// contact (if the pair is a shallow support-over-face-interior case) and
/// print `FNSURVEY kind deg` (kind = partner leaf: cyl/hull/box).
fn survey_manifold<D>(m: &ContactManifold<(), D>, l1: &dyn Shape, l2: &dyn Shape, pos12: &Isometry3<f32>, pos21: &Isometry3<f32>, band: f32) {
    let Some(dmin) = m.points.iter().map(|p| p.dist).min_by(f32::total_cmp) else { return };
    if dmin.abs() > 1e-3 {
        return;
    }
    let s1 = face_side(l1, l2, pos12).map(|s| s.0);
    let s2 = face_side(l2, l1, pos21).map(|s| s.0);
    let face_is_1 = match (s1, s2) {
        (Some(a), Some(b)) => a >= b,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => return,
    };
    let (face, other, pos) = if face_is_1 { (l1, l2, pos12) } else { (l2, l1, pos21) };
    let Some(hit) = face_contact(face, other, pos, band) else { return };
    let parry_n = if face_is_1 { m.local_n1 } else { m.local_n2 };
    let c = parry_n.normalize().dot(&hit.n).clamp(-1., 1.);
    let kind = if other.as_cylinder().is_some() { "cyl" } else if other.as_convex_polyhedron().is_some() { "hull" } else if other.as_cuboid().is_some() { "box" } else { "other" };
    eprintln!("FNSURVEY {kind} {:.4}", c.acos().to_degrees());
}

/// Replace shallow face-contact manifolds by the exact face normal and
/// support points. `old` carries last step's manifolds (warm starts).
pub(crate) fn correct<D: Copy + Default>(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut [ContactManifold<(), D>],
    old: &[ContactManifold<(), D>],
    annular: impl Fn(u32, u32) -> bool,
) {
    if !enabled() {
        return;
    }
    for m in manifolds.iter_mut() {
        if m.points.is_empty() || annular(m.subshape1, m.subshape2) {
            continue;
        }
        let (Some(l1), Some(l2)) = (leaf(first, m.subshape1), leaf(second, m.subshape2)) else { continue };
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        let pos21 = pos12.inverse();
        if survey() {
            survey_manifold(m, l1, l2, &pos12, &pos21, band);
        }
        // Scope: a solid cylinder's SIDE on a planar face (the measured
        // parry defect). Caps are cap_contact's; polyhedral pairs keep
        // parry + face_clip.
        let poly = crate::env_flag!("LEGOPHYS_FACE_NORMAL_POLY");
        let face_is_1 = match (l1.as_cylinder().is_some(), l2.as_cylinder().is_some()) {
            (false, true) => true,
            (true, false) => false,
            (false, false) if poly => {
                match (face_side(l1, l2, &pos12).map(|s| s.0), face_side(l2, l1, &pos21).map(|s| s.0)) {
                    (Some(a), Some(b)) => a >= b,
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => continue,
                }
            }
            _ => continue,
        };
        let (face, cyl, pos) = if face_is_1 { (l1, l2, &pos12) } else { (l2, l1, &pos21) };
        let Some((_, _, n)) = face_side(face, cyl, pos) else { continue };
        if cyl.as_cylinder().is_some() && (pos.rotation * Vector3::y()).dot(&n).abs() > SIDE {
            continue;
        }
        let hit = face_contact(face, cyl, pos, band);
        if crate::env_flag!("LEGOPHYS_DIAG_FACE_NORMAL") {
            eprintln!(
                "FN ({},{}) face_is_1 {face_is_1} band {band:.4} parry_pts {} -> {:?}",
                m.subshape1, m.subshape2, m.points.len(),
                hit.as_ref().map(|h| (h.gap, h.points.len()))
            );
        }
        let Some(hit) = hit else { continue };
        let prev: Vec<(Point3<f32>, D)> = old
            .iter()
            .filter(|o| o.subshape1 == m.subshape1 && o.subshape2 == m.subshape2)
            .flat_map(|o| o.points.iter().map(|p| (p.local_p1, p.data)))
            .collect();
        let mut pts = Vec::new();
        for (g, foot, on_other) in hit.points {
            let (p1, p2) = if face_is_1 { (foot, on_other) } else { (on_other, foot) };
            let mut t = TrackedContact::new(p1, p2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, g);
            t.data = prev
                .iter()
                .map(|p| ((p.0 - p1).norm_squared(), p.1))
                .filter(|p| p.0 < 0.09)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|p| p.1)
                .unwrap_or_default();
            pts.push(t);
        }
        if face_is_1 {
            m.local_n1 = hit.n;
            m.local_n2 = pos21 * -hit.n;
        } else {
            m.local_n2 = hit.n;
            m.local_n1 = pos12 * -hit.n;
        }
        m.points = pts;
    }
}

/// FN2: normal-only correction for polyhedral (cuboid/hull) leaf pairs.
///
/// parry's near-zero-distance GJK normal is off for hull/box pairs too
/// (s758 b740_end: hull 300/901, box 261/6330 manifolds > 1 deg, max 8.8
/// deg; rest88 hull 350/1050). Rebuilding the points (FN1-style) lost
/// face_clip's full-face patch (s203 wedge creep 2.8 mm), so here only the
/// NORMAL is replaced: when the SAT face (support over the face interior,
/// gap in [-SHALLOW, band]) exists, the manifold takes that face normal and
/// every parry point is re-expressed on it (foot on the face plane, gap
/// along n); warm starts stay on their points. Runs before face_clip, whose
/// reference face then follows the corrected normal.
/// Off: LEGOPHYS_NO_FACE_NORMAL_POLY=1 (and LEGOPHYS_NO_FACE_NORMAL).
pub(crate) fn correct_poly<D>(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut [ContactManifold<(), D>],
) {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    if !enabled() || !*ON.get_or_init(|| !crate::env_on("LEGOPHYS_NO_FACE_NORMAL_POLY")) {
        return;
    }
    for m in manifolds.iter_mut() {
        // Scope: GJK's normal degenerates at near-zero distance only; at
        // larger separations its normal is the exact closest-pair direction
        // (and the SAT here is O(faces x vertices): gen30 +40% per tick when
        // it ran for every speculative manifold).
        if m.points.is_empty() || m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min) > SHALLOW {
            continue;
        }
        let (Some(l1), Some(l2)) = (leaf(first, m.subshape1), leaf(second, m.subshape2)) else { continue };
        let poly = |s: &dyn Shape| s.as_cuboid().is_some() || s.as_convex_polyhedron().is_some();
        if !poly(l1) || !poly(l2) {
            continue;
        }
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        let pos21 = pos12.inverse();
        let (Some(s1), Some(s2)) = (face_side(l1, l2, &pos12), face_side(l2, l1, &pos21)) else { continue };
        let face_is_1 = s1.0 >= s2.0;
        let (face, other, pos, (gap, k, n)) = if face_is_1 { (l1, l2, pos12, s1) } else { (l2, l1, pos21, s2) };
        if !(gap >= -SHALLOW && gap <= band) {
            continue;
        }
        let Some(sm) = crate::hull_support::support_map(other) else { continue };
        let s = pos * sm.local_support_point(&pos.inverse_transform_vector(&-n));
        if !in_face(face, k, &(s - n * gap)) {
            continue;
        }
        let d = faces(face).unwrap()[k].1;
        if survey() {
            let parry_n = if face_is_1 { m.local_n1 } else { m.local_n2 };
            eprintln!("FN2 {:.4}", parry_n.normalize().dot(&n).clamp(-1., 1.).acos().to_degrees());
        }
        for p in m.points.iter_mut() {
            // partner point in the face leaf frame
            let q = if face_is_1 { pos * p.local_p2 } else { pos * p.local_p1 };
            let g = n.dot(&q.coords) - d;
            let foot = q - n * g;
            if face_is_1 {
                p.local_p1 = foot;
            } else {
                p.local_p2 = foot;
            }
            p.dist = g;
        }
        if face_is_1 {
            m.local_n1 = n;
            m.local_n2 = pos21 * -n;
        } else {
            m.local_n2 = n;
            m.local_n1 = pos12 * -n;
        }
    }
}

/// T1v: speculative vertex rows for a polyhedral leaf falling onto a face.
///
/// parry builds a polyhedral manifold from the incident FEATURE: a plate
/// tilted by ~1 deg onto the table touches with an edge, so the manifold
/// only carries points along that edge, however large the swept prediction
/// band is. s1133: a 3867p02 baseplate (174 mm hull, 40 vertices) lands on
/// one edge, rotates flat at 13 rad/s, and the far edge (3.0 mm above the
/// table at tick 55, closing 3.7 mm/tick, band 5.8 mm) has no row: 0.73 mm
/// deep in one tick (1.64 mm in the pile). Every partner vertex within the
/// band above the contact face, over the face interior and not already
/// carried by a row (MERGE_V), becomes a speculative row (bias gap/h, the
/// existing speculative rule). Returns one manifold per leaf manifold in
/// body frames (subshapes MARK), to be appended for this tick only.
/// Off: LEGOPHYS_NO_T1_VERTICES=1.
/// DIAG A/B: LEGOPHYS_T1V_OLD=1 runs the original (recomputing) selection.
fn t1v_old() -> bool {
    crate::env_flag!("LEGOPHYS_T1V_OLD")
}
thread_local! {
    pub(crate) static T1V_T: std::cell::Cell<(u64, f64)> = const { std::cell::Cell::new((0, 0.)) };
}
pub(crate) fn speculative_vertices<D: Copy + Default>(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &[ContactManifold<(), D>],
) -> Vec<ContactManifold<(), D>> {
    let t = std::time::Instant::now();
    let out = speculative_vertices_inner(first, second, relative, band, manifolds);
    if crate::env_flag!("LEGOPHYS_DIAG_T1V_TIME") {
        T1V_T.with(|c| {
            let (n, s) = c.get();
            let v = (n + 1, s + t.elapsed().as_secs_f64());
            c.set(v);
            if v.0 % 20000 == 0 { eprintln!("T1VTIME calls {} s {:.4}", v.0, v.1); }
        });
    }
    out
}
fn speculative_vertices_inner<D: Copy + Default>(
    first: &dyn Shape,
    second: &dyn Shape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &[ContactManifold<(), D>],
) -> Vec<ContactManifold<(), D>> {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| !crate::env_on("LEGOPHYS_NO_T1_VERTICES")) {
        return Vec::new();
    }
    const MERGE_V: f32 = 0.5;
    let mut out = Vec::new();
    for m in manifolds {
        if m.points.is_empty() || m.subshape1 == crate::spin_predict::MARK {
            continue;
        }
        let (Some(l1), Some(l2)) = (leaf(first, m.subshape1), leaf(second, m.subshape2)) else { continue };
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        let pos21 = pos12.inverse();
        // Exact reuse: the partner must be polyhedral (cheap type test, no
        // vertex allocation) before its face_side SAT is run, and the chosen
        // side's (gap, k, n) is kept instead of recomputing face_side.
        let poly = |s: &dyn Shape| s.as_cuboid().is_some() || s.as_convex_polyhedron().is_some();
        let f1 = if poly(l2) || t1v_old() { face_side(l1, l2, &pos12).filter(|_| poly(l2)) } else { None };
        let f2 = if poly(l1) || t1v_old() { face_side(l2, l1, &pos21).filter(|_| poly(l1)) } else { None };
        let face_is_1 = match (f1.map(|s| s.0), f2.map(|s| s.0)) {
            (Some(a), Some(b)) => a >= b,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => continue,
        };
        let (face, other, pos) = if face_is_1 { (l1, l2, pos12) } else { (l2, l1, pos21) };
        let Some((_, k, n)) = (if t1v_old() { face_side(face, other, &pos) } else if face_is_1 { f1 } else { f2 }) else { continue };
        let d = faces(face).unwrap()[k].1;
        // Existing rows, as points on the partner (its leaf frame).
        let existing: Vec<Point3<f32>> = m.points.iter().map(|p| if face_is_1 { p.local_p2 } else { p.local_p1 }).collect();
        let mut mk = ContactManifold::<(), D>::with_data(crate::spin_predict::MARK, crate::spin_predict::MARK, ());
        let (sp1, sp2) = (m.subshape_pos1.unwrap_or_default(), m.subshape_pos2.unwrap_or_default());
        for q in vertices(other).unwrap() {
            let s = pos * q;
            let g = n.dot(&s.coords) - d;
            if !(g > -SHALLOW && g <= band) || existing.iter().any(|e| (e - q).norm() < MERGE_V) {
                continue;
            }
            let foot = s - n * g;
            if !in_face(face, k, &foot) {
                continue;
            }
            let (p1, p2) = if face_is_1 { (sp1 * foot, sp2 * q) } else { (sp1 * q, sp2 * foot) };
            mk.points.push(TrackedContact::new(p1, p2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, g));
        }
        if mk.points.is_empty() {
            continue;
        }
        if face_is_1 {
            mk.local_n1 = sp1 * n;
            mk.local_n2 = sp2 * (pos21 * -n);
        } else {
            mk.local_n2 = sp2 * n;
            mk.local_n1 = sp1 * (pos12 * -n);
        }
        out.push(mk);
    }
    out
}

/// Vertices of a polyhedral leaf (hull points, cuboid corners).
fn vertices(shape: &dyn Shape) -> Option<Vec<Point3<f32>>> {
    if let Some(c) = shape.as_cuboid() {
        let h = c.half_extents;
        Some((0..8).map(|i| Point3::new(if i & 1 == 0 { -h.x } else { h.x }, if i & 2 == 0 { -h.y } else { h.y }, if i & 4 == 0 { -h.z } else { h.z })).collect())
    } else {
        shape.as_convex_polyhedron().map(|p| p.points().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::UnitQuaternion;
    use rapier3d::parry::shape::{Cuboid, Cylinder};

    /// FN1 PURE: a 30374-sized cylinder (r 1.6, half-length 16) lying on a
    /// table cuboid, rolled about its own axis through 0..360 deg at gaps
    /// from 5 um penetration to 1e-7 mm: the manifold normal is the table
    /// normal to 1e-4 and both ends are carried (2 points, equal gaps).
    #[test]
    fn fn1_rolling_cylinder_on_face_keeps_face_normal_at_every_phase() {
        let table = Cuboid::new(Vector3::new(200., 200., 5.));
        let bar = Cylinder::new(16., 1.6);
        for gap in [-0.005f32, 0., 1e-7, 2e-8, 0.004] {
            for deg in (0..360).step_by(7) {
                let roll = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), (deg as f32).to_radians());
                // cylinder axis (local y) -> world y, rolled about it.
                let pos = Isometry3::from_parts(Vector3::new(3., 1., 5. + 1.6 + gap).into(), roll);
                let hit = face_contact(&table, &bar, &pos, 0.02).expect("face contact");
                assert!((hit.n - Vector3::z()).norm() < 1e-4, "deg {deg} gap {gap} n {:?}", hit.n);
                assert!((hit.gap - gap).abs() < 2e-4, "deg {deg} gap {gap} got {}", hit.gap);
                assert_eq!(hit.points.len(), 2, "deg {deg}: {:?}", hit.points);
                let ys: Vec<f32> = hit.points.iter().map(|p| p.1.y).collect();
                assert!(ys.iter().any(|y| (y - 17.).abs() < 0.01) && ys.iter().any(|y| (y + 15.).abs() < 0.01), "{ys:?}");
            }
        }
    }

    /// Over an edge (foot outside the face) and deep contacts keep parry.
    #[test]
    fn fn1_edge_and_deep_contacts_are_left_to_parry() {
        let table = Cuboid::new(Vector3::new(10., 10., 5.));
        let bar = Cylinder::new(16., 1.6);
        let over_edge = Isometry3::translation(0., 10.5, 5. + 1.6);
        assert!(face_contact(&table, &bar, &over_edge, 0.02).is_none());
        let deep = Isometry3::translation(0., 0., 5. + 1.6 - 0.5);
        assert!(face_contact(&table, &bar, &deep, 0.02).is_none());
    }

    /// A slightly yawed bar approaching a wall face: both ends are carried,
    /// the trailing one as a speculative point at its own (larger) gap
    /// (rim_bar: dropping it let the far end pass the wall by 0.73 mm).
    #[test]
    fn fn1_yawed_bar_keeps_trailing_end_as_speculative_point() {
        let wall = Cuboid::new(Vector3::new(2.5, 400., 7.5));
        let bar = Cylinder::new(16., 1.6);
        let yaw = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.002);
        let pos = Isometry3::from_parts(Vector3::new(-2.5 - 1.6 - 0.05, 0., 0.).into(), yaw);
        let hit = face_contact(&wall, &bar, &pos, 0.6).unwrap();
        assert!((hit.n + Vector3::x()).norm() < 1e-6);
        assert_eq!(hit.points.len(), 2, "{:?}", hit.points);
        let mut g: Vec<f32> = hit.points.iter().map(|p| p.0).collect();
        g.sort_by(f32::total_cmp);
        assert!((g[1] - g[0] - 32. * 0.002).abs() < 1e-3, "{g:?}");
    }

    /// A lying cylinder at any yaw keeps both ends (accept cylinder_case1:
    /// an oblique tangent basis kept one point and it rocked forever).
    #[test]
    fn fn1_lying_cylinder_at_any_yaw_keeps_both_ends() {
        let table = Cuboid::new(Vector3::new(200., 200., 5.));
        let bar = Cylinder::new(16.4, 7.6);
        for deg in (0..180).step_by(11) {
            let yaw = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), (deg as f32).to_radians());
            let pos = Isometry3::from_parts(Vector3::new(1., 2., 5. + 7.6 - 0.005).into(), yaw);
            let hit = face_contact(&table, &bar, &pos, 0.04).unwrap();
            assert_eq!(hit.points.len(), 2, "yaw {deg}: {:?}", hit.points);
            let d = (hit.points[0].1 - hit.points[1].1).norm();
            assert!((d - 32.8).abs() < 0.01, "yaw {deg}: ends {d}");
        }
    }

    /// T1v PURE: a 174 mm plate tilted 1 deg about x, touching the table
    /// with its -y edge (manifold rows only there, as parry builds them):
    /// the far +y corners, 3 mm up, get speculative rows inside a 5.8 mm
    /// band and none outside a 1 mm band; touching corners are not doubled.
    #[test]
    fn t1v_tilted_plate_far_edge_gets_speculative_vertex_rows() {
        let table = Cuboid::new(Vector3::new(400., 400., 5.));
        let plate = Cuboid::new(Vector3::new(87., 87., 1.6));
        let tilt = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 1f32.to_radians());
        let lift = 1.6 * tilt.angle().cos() + 87. * tilt.angle().sin();
        let pos = Isometry3::from_parts(Vector3::new(0., 0., 5. + lift + 0.001).into(), tilt);
        let mut m = ContactManifold::<(), f32>::with_data(0, 0, ());
        for x in [-87f32, 87.] {
            let q = Point3::new(x, -87., -1.6);
            let s = pos * q;
            m.points.push(TrackedContact::new(Point3::new(s.x, s.y, 5.), q, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, s.z - 5.));
        }
        m.local_n1 = Vector3::z();
        let out = speculative_vertices(&table, &plate, &pos, 5.8, std::slice::from_ref(&m));
        assert_eq!(out.len(), 1);
        let mut g: Vec<f32> = out[0].points.iter().map(|p| p.dist).collect();
        g.sort_by(f32::total_cmp);
        // far bottom corners (2) + far top corners (2, 3.2 mm: also in band)
        assert_eq!(g.len(), 4, "{g:?}");
        assert!(g[..2].iter().all(|g| (g - 2. * 87. * 1f32.to_radians().sin() - 0.001).abs() < 0.01), "{g:?}");
        assert!((out[0].local_n1 - Vector3::z()).norm() < 1e-6);
        assert!(speculative_vertices(&table, &plate, &pos, 1.0, std::slice::from_ref(&m)).is_empty());
    }

    /// FN2 PURE: a box 1e-7 mm above a table face, its parry manifold
    /// carrying a 9-deg-off normal: the normal becomes the face normal and
    /// each point's gap is its height above the face; points are kept.
    #[test]
    fn fn2_poly_manifold_gets_face_normal_points_kept() {
        let table = Cuboid::new(Vector3::new(50., 50., 5.));
        let b = Cuboid::new(Vector3::new(4., 2., 1.));
        let pos = Isometry3::translation(1., 2., 6. + 1e-7);
        let mut m = ContactManifold::<(), f32>::with_data(0, 0, ());
        for (x, y) in [(-4f32, -2f32), (4., -2.), (4., 2.), (-4., 2.)] {
            let q = Point3::new(x, y, -1.);
            let mut t = TrackedContact::new(Point3::new(1. + x, 2. + y, 5.), q, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, 0.);
            t.data = 7.;
            m.points.push(t);
        }
        let bad = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 9f32.to_radians()) * Vector3::z();
        m.local_n1 = bad;
        correct_poly(&table, &b, &pos, 0.02, std::slice::from_mut(&mut m));
        assert!((m.local_n1 - Vector3::z()).norm() < 1e-6);
        assert!((m.local_n2 + Vector3::z()).norm() < 1e-6);
        assert_eq!(m.points.len(), 4);
        assert!(m.points.iter().all(|p| p.dist.abs() < 1e-5 && p.data == 7.));
    }

    /// A box resting flat on a box face: normal = face normal, 4 corners.
    #[test]
    fn fn1_box_on_box_face_gives_corners() {
        let table = Cuboid::new(Vector3::new(50., 50., 5.));
        let b = Cuboid::new(Vector3::new(4., 2., 1.));
        let yaw = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.3);
        let pos = Isometry3::from_parts(Vector3::new(1., 2., 6. + 1e-7).into(), yaw);
        let hit = face_contact(&table, &b, &pos, 0.02).unwrap();
        assert!((hit.n - Vector3::z()).norm() < 1e-6);
        assert!(hit.points.len() >= 2 && hit.points.len() <= 5, "{:?}", hit.points);
    }
}
