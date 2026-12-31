//! Contacts for the real-time step (LEGOPHYS_REALTIME=1): one search per tick, and only where something changed.
//!
//! Most pairs of a pile move against each other by micrometres per tick even while a hand presses on it, and a new
//! search costs a hundred times as much as measuring known contact points again. So every pair keeps up to four points
//! per contact plane, fixed to both pieces. Each tick their gaps and places follow from the poses alone. A pair is
//! searched anew once any point of the region where the two can touch has moved by more than `bound` against the other
//! piece since the last search; a pair without contact, once it could have closed the distance found then.
//!
//! The search itself is the one of the usual engine (tubes, studs, hulls, tables), so what counts as touching is the same.
use super::*;
use crate::fast_touch::{Spot, Touch};
use rapier3d::na::{Matrix3, Point3, Unit, Vector3};
use rapier3d::parry::bounding_volume::{Aabb, BoundingVolume};

/// Contacts are reported from this gap on (mm), plus what the two can close within the tick, up to `FAR`.
const MARGIN: f64 = 0.2;
const FAR: f64 = 2.;
/// Normals that differ by less than this (cosine) share a contact plane.
const PLANE: f64 = 0.98;
/// A point found anew within this distance (mm) of an old one is the old one.
const SAME: f64 = 0.5;
const PER_PLANE: usize = 4;
const PER_PAIR: usize = 8;

#[derive(Clone)]
struct Known {
    on: [Point3<f64>; 2],
    /// Seen from the first body.
    normal: V,
    friction: f64,
    plane: u8,
    id: u32,
}

#[derive(Default)]
struct Seen {
    /// The second body as seen from the first at the last search, and how far that search reached.
    at: Option<Isometry3<f64>>,
    reach: f64,
    /// Without a contact: how far apart they are at least.
    apart: f64,
    points: Vec<Known>,
    next: u32,
    tick: u32,
    leaves: Vec<LeafPair>,
}

/// What was found for two sub-shapes, and where.
struct LeafPair {
    key: (u32, u32),
    at: Isometry3<f64>,
    reach: f64,
    points: Vec<Known>,
}

/// A sub-shape in a box of its own.
struct Leaf {
    pos: Isometry3<f32>,
    centre: Point3<f32>,
    axes: Matrix3<f32>,
    half: Vector3<f32>,
    radius: f32,
}

/// The sub-shapes of one body and the box around them all, in the body's frame.
struct Leaves {
    all: Vec<Leaf>,
    compound: bool,
    middle: Vector3<f32>,
    half: Vector3<f32>,
}

impl Leaves {
    fn new(shape: &SharedShape) -> Self {
        let one = |pos: Isometry3<f32>, s: &SharedShape| {
            let b = s.compute_local_aabb();
            let half = b.half_extents();
            Leaf { pos, centre: pos * b.center(), axes: pos.rotation.to_rotation_matrix().into_inner(), half, radius: half.norm() }
        };
        let compound = shape.as_compound();
        let all = compound.map_or_else(|| vec![one(Isometry3::identity(), shape)], |c| c.shapes().iter().map(|(p, s)| one(*p, s)).collect());
        let whole = shape.compute_local_aabb();
        Leaves { all, compound: compound.is_some(), middle: whole.center().coords, half: whole.half_extents() }
    }
}

/// How far a ball is from an upright box, at least.
fn ball_box(centre: &Vector3<f32>, radius: f32, half: &Vector3<f32>) -> f32 {
    (centre.abs() - half).map(|x| x.max(0.)).norm() - radius
}

/// How far apart two boxes are, at least (separating axes, no more of them once it is more than `enough`); for boxes that
/// overlap, minus the most that anything inside them can. `to` and `turn` place the second in the first one's axes.
fn boxes_apart(a: &Vector3<f32>, b: &Vector3<f32>, to: &Vector3<f32>, turn: &Matrix3<f32>, enough: f32) -> f32 {
    let size = turn.abs();
    let mut most = (to.abs() - a - size * b).max();
    most = most.max((turn.tr_mul(to).abs() - b - size.tr_mul(a)).max());
    if most > enough {
        return most;
    }
    for i in 0..3 {
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        for j in 0..3 {
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            let length = (1. - turn[(i, j)] * turn[(i, j)]).max(0.).sqrt();
            // Nearly parallel edges add nothing to the faces.
            if length < 1e-2 {
                continue;
            }
            let reach = a[i1] * size[(i2, j)] + a[i2] * size[(i1, j)] + b[j1] * size[(i, j2)] + b[j2] * size[(i, j1)];
            most = most.max(((to[i2] * turn[(i1, j)] - to[i1] * turn[(i2, j)]).abs() - reach) / length);
        }
    }
    most
}

/// What a tick took, for the timing report.
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct Count {
    pub near: usize,
    pub measured: usize,
    pub searched: usize,
    pub touching: usize,
    pub points: usize,
    pub many: usize,
    pub sweep_s: f64,
    pub measure_s: f64,
    pub search_s: f64,
}

#[derive(Default)]
pub(crate) struct Finder {
    seen: std::collections::HashMap<(u32, u32), Seen>,
    last: Vec<Isometry3<f64>>,
    leaves: Vec<Leaves>,
    /// The arm's links, thinned.
    thin: Vec<SharedShape>,
    tick: u32,
    /// Largest relative motion (mm) before a pair is searched again.
    pub bound: f64,
    pub count: Count,
}

/// How much of a printed part (mm) its thinned hull may leave out.
const THIN: f32 = 0.03;

/// A hull with thousands of corners (the arm's printed parts), with only those that shape it by more than `THIN`.
fn thinned(shape: &SharedShape) -> SharedShape {
    if let Some(c) = shape.as_compound() {
        return SharedShape::compound(c.shapes().iter().map(|(p, s)| (*p, thinned(s))).collect());
    }
    let Some(hull) = shape.as_convex_polyhedron().filter(|h| h.points().len() > 100) else { return shape.clone() };
    thread_local! { static DONE: std::cell::RefCell<Vec<(Vec<Point3<f32>>, SharedShape)>> = const { std::cell::RefCell::new(Vec::new()) }; }
    let points = hull.points();
    if let Some(done) = DONE.with(|d| d.borrow().iter().find(|d| d.0 == points).map(|d| d.1.clone())) {
        return done;
    }
    let mut taken = vec![false; points.len()];
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let far = |i: &usize| points[*i].coords.dot(&Vector3::new(x as f32, y as f32, z as f32));
                taken[(0..points.len()).max_by(|a, b| far(a).total_cmp(&far(b))).unwrap()] = true;
            }
        }
    }
    let thin = loop {
        let some: Vec<Point3<f32>> = points.iter().zip(&taken).filter(|x| *x.1).map(|x| *x.0).collect();
        let Some(new) = crate::face_normal::convex_hull(&some) else { break shape.clone() };
        let h = new.as_convex_polyhedron().unwrap();
        let faces: Vec<(Vector3<f32>, f32)> = h.faces().iter().map(|f| {
            let p = h.points()[h.vertices_adj_to_face()[f.first_vertex_or_edge as usize] as usize];
            (*f.normal, f.normal.dot(&p.coords))
        }).collect();
        // The point furthest outside each face joins.
        let mut furthest = vec![(THIN, usize::MAX); faces.len()];
        for (i, p) in points.iter().enumerate().filter(|x| !taken[x.0]) {
            let (f, out) = faces.iter().map(|(n, d)| n.dot(&p.coords) - d).enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            if out > furthest[f].0 {
                furthest[f] = (out, i);
            }
        }
        let mut done = true;
        for (_, i) in furthest.into_iter().filter(|f| f.1 != usize::MAX) {
            taken[i] = true;
            done = false;
        }
        if done {
            break new;
        }
    };
    if crate::env_flag!("LEGOPHYS_DIAG_CONTACT_KINDS") {
        eprintln!("THIN {} of {} corners", thin.as_convex_polyhedron().unwrap().points().len(), points.len());
    }
    DONE.with(|d| d.borrow_mut().push((points.to_vec(), thin.clone())));
    thin
}

/// The arm's links are the bodies after the last piece.
pub(crate) struct Links<'a> {
    pub shapes: &'a [SharedShape],
    pub poses: &'a [Isometry3<f64>],
    pub friction: [f64; 6],
}

impl Finder {
    pub fn new(bound: f64) -> Self {
        Finder { bound, ..Default::default() }
    }

    pub fn find(&mut self, geometry: &Geometry, poses: &[Isometry3<f64>], links: &Links, out: &mut Vec<Touch>) {
        let clock = busy();
        out.clear();
        self.tick = self.tick.wrapping_add(1);
        let pieces = poses.len();
        let all: Vec<Isometry3<f64>> = poses.iter().chain(links.poses).copied().collect();
        if self.last.len() != all.len() {
            self.last.clone_from(&all);
            self.seen.clear();
        }
        if self.leaves.len() != all.len() {
            self.thin = links.shapes.iter().map(thinned).collect();
        }
        let thin = std::mem::take(&mut self.thin);
        let links = &Links { shapes: &thin, ..*links };
        let shape = |i: usize| if i < pieces { geometry.shape(i) } else { &links.shapes[i - pieces] };
        if self.leaves.len() != all.len() {
            self.leaves = (0..all.len()).map(|i| Leaves::new(shape(i))).collect();
        }
        // How far any point of a body has moved since the last tick; it can move as far again until the next one.
        let boxes: Vec<Aabb> = all.iter().enumerate().map(|(i, p)| shape(i).compute_aabb(&p.cast())).collect();
        let pace: Vec<f64> = (0..all.len()).map(|i| {
            if i == 0 { return 0. }
            let (now, before) = (&all[i], &self.last[i]);
            let turn = 2. * (before.rotation.inverse() * now.rotation).imag().norm();
            (now.translation.vector - before.translation.vector).norm() + turn * f64::from(2. * boxes[i].half_extents().norm())
        }).collect();
        // Sweep along x.
        let wide: Vec<Aabb> = boxes.iter().zip(&pace).map(|(b, p)| b.loosened((0.5 * MARGIN + p.min(FAR)) as f32)).collect();
        let mut order: Vec<usize> = (1..all.len()).collect();
        order.sort_unstable_by(|&a, &b| wide[a].mins.x.total_cmp(&wide[b].mins.x));
        let mut near: Vec<(usize, usize)> = order.iter().filter(|&&i| wide[i].intersects(&wide[0])).map(|&i| (0, i)).collect();
        for (k, &a) in order.iter().enumerate() {
            for &b in &order[k + 1..] {
                if wide[b].mins.x > wide[a].maxs.x {
                    break;
                }
                // The arm's own links do not collide here.
                if (a < pieces || b < pieces) && wide[a].intersects(&wide[b]) {
                    near.push((a.min(b), a.max(b)));
                }
            }
        }
        near.sort_unstable();
        let mut count = Count { near: near.len(), sweep_s: busy() - clock, ..Default::default() };
        let mut searching = 0.;
        tube::QUICK.with(|q| q.set(true));
        for (a, b) in near {
            let seen = self.seen.entry((a as u32, b as u32)).or_default();
            seen.tick = self.tick;
            let relative = all[a].inv_mul(&all[b]);
            let reach = (MARGIN + pace[a] + pace[b]).min(FAR);
            let old = seen.at.is_some_and(|at| {
                let (middle, radius) = region(&boxes[a], &boxes[b], reach);
                let middle = all[b].inverse_transform_point(&middle);
                let turn = 2. * (at.rotation.inverse() * relative.rotation).imag().norm();
                let moved = (relative * middle - at * middle).norm() + turn * radius;
                if seen.points.is_empty() { moved + reach <= seen.apart } else { moved <= self.bound && reach <= seen.reach + self.bound }
            });
            if old {
                count.measured += 1;
            } else {
                let clock = watch();
                seen.search(geometry, links, (a, b), pieces, &self.leaves, &relative, reach + self.bound, self.bound);
                let spent = watch() - clock;
                searching += spent;
                tally(|| format!("pair {}", if b >= pieces { format!("link {}", b - pieces) } else if a == 0 { "table".into() } else { "pieces".into() }), spent);
                count.searched += 1;
            }
            let from = out.len();
            seen.measure(&all, (a, b), [centre(geometry, a, pieces), centre(geometry, b, pieces)], reach, out);
            let points: usize = out[from..].iter().map(|t| t.count as usize).sum();
            count.points += points;
            count.touching += usize::from(points > 0);
            count.many += usize::from(points > PER_PLANE);
        }
        tube::QUICK.with(|q| q.set(false));
        let tick = self.tick;
        self.seen.retain(|_, s| s.tick == tick);
        self.last = all;
        count.search_s = searching;
        count.measure_s = busy() - clock - count.sweep_s - searching;
        self.count = count;
        self.thin = thin;
        tally_tick();
    }
}

/// Processor time of this thread (s): other programs on the machine do not count.
pub(crate) fn busy() -> f64 {
    #[repr(C)]
    struct Time { s: i64, ns: i64 }
    extern "C" { fn clock_gettime(clock: i32, time: *mut Time) -> i32; }
    let mut t = Time { s: 0, ns: 0 };
    // SAFETY: the call fills the struct it is given; 3 is CLOCK_THREAD_CPUTIME_ID on Linux.
    unsafe { clock_gettime(3, &mut t) };
    t.s as f64 + t.ns as f64 * 1e-9
}

/// `busy` while a report is asked for: the clock is a system call, which would add up over the pairs.
fn watch() -> f64 {
    if crate::env_flag!("LEGOPHYS_DIAG_CONTACT_KINDS") || crate::env_flag!("LEGOPHYS_DIAG_CONTACT_PARTS") { busy() } else { 0. }
}

thread_local! { static PARTS: std::cell::Cell<[f64; 8]> = const { std::cell::Cell::new([0.; 8]) }; }
/// Timing report only: seconds and calls by what a search did.
fn part(k: usize, s: f64) {
    PARTS.with(|p| { let mut x = p.get(); x[k] += s; p.set(x); });
}

thread_local! { static TALLY: std::cell::RefCell<(usize, std::collections::BTreeMap<String, (usize, f64)>)> = const { std::cell::RefCell::new((0, std::collections::BTreeMap::new())) }; }
/// Timing report only (LEGOPHYS_DIAG_CONTACT_KINDS): calls and time by kind.
fn tally(kind: impl FnOnce() -> String, s: f64) {
    if crate::env_flag!("LEGOPHYS_DIAG_CONTACT_KINDS") {
        TALLY.with(|t| { let mut t = t.borrow_mut(); let e = t.1.entry(kind()).or_default(); e.0 += 1; e.1 += s; });
    }
}
/// Answers that overlapped more than possible, and those of them that the one-shot query did not put right.
static BAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn tally_tick() {
    if crate::env_flag!("LEGOPHYS_DIAG_CONTACT_KINDS") {
        TALLY.with(|t| {
            let mut t = t.borrow_mut();
            t.0 += 1;
            if t.0 == 250 {
                for (k, (n, s)) in std::mem::take(&mut t.1) {
                    eprintln!("KIND {k:34} {:8.1} per tick {:8.1} us per tick {:7.2} us each", n as f64 / 250., s * 1e6 / 250., s * 1e6 / n as f64);
                }
                let x = PARTS.with(|p| p.replace([0.; 8])).map(|x| x / 250.);
                eprintln!("PARTS us: boxes {:.0} convex {:.0} tubes {:.0} faces {:.0} choosing {:.0} | sub-shape pairs near {:.0} searched {:.0} | impossible overlaps so far {BAD:?}, dropped {LOST:?}", x[0] * 1e6, x[1] * 1e6, x[2] * 1e6, x[3] * 1e6, x[4] * 1e6, x[5], x[6]);
                t.0 = 0;
            }
        });
    }
}

fn centre(geometry: &Geometry, i: usize, pieces: usize) -> Point3<f64> {
    if i < pieces { geometry.center(i) } else { Point3::origin() }
}

/// Where two bodies can touch: middle and largest distance from there.
fn region(a: &Aabb, b: &Aabb, reach: f64) -> (Point3<f64>, f64) {
    let (low, high) = (a.mins.coords.sup(&b.mins.coords).cast::<f64>(), a.maxs.coords.inf(&b.maxs.coords).cast::<f64>());
    (((low + high) * 0.5).into(), 0.5 * (high - low).map(|x| x.abs() + reach).norm())
}

impl Seen {
    fn measure(&self, all: &[Isometry3<f64>], (a, b): (usize, usize), centres: [Point3<f64>; 2], reach: f64, out: &mut Vec<Touch>) {
        let (pa, pb) = (&all[a], &all[b]);
        let mut plane = u8::MAX;
        for k in &self.points {
            let (x, y) = (pa * k.on[0], pb * k.on[1]);
            let normal = pa.rotation * k.normal;
            let gap = normal.dot(&(y - x));
            if gap > reach {
                continue;
            }
            if k.plane != plane {
                plane = k.plane;
                out.push(Touch { pair: [a as u32, b as u32], normal, friction: k.friction, count: 0, points: [Spot::default(); PER_PLANE] });
            }
            let touch = out.last_mut().unwrap();
            let middle = x + (y - x) * 0.5;
            touch.points[touch.count as usize] = Spot { arms: [middle - pa * centres[0], middle - pb * centres[1]], gap, id: k.id };
            touch.count += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search(&mut self, geometry: &Geometry, links: &Links, (a, b): (usize, usize), pieces: usize, leaves: &[Leaves], relative: &Isometry3<f64>, reach: f64, bound: f64) {
        let rel: Isometry3<f32> = relative.cast();
        let prediction = reach as f32;
        let c0 = watch();
        let (first, second) = (geometry.shape(a), if b < pieces { geometry.shape(b) } else { &links.shapes[b - pieces] });
        let (na, nb) = (geometry.annuli(a), if b < pieces { geometry.annuli(b) } else { &crate::collision::SOLID });
        let (la, lb) = (&leaves[a], &leaves[b]);
        // Sub-shapes that reach the other body's box.
        let back = rel.inverse();
        let mut apart = f32::MAX;
        let mut reaching = |l: &Leaves, other: &Leaves, to: &Isometry3<f32>| -> Vec<(u32, Point3<f32>)> {
            l.all.iter().enumerate().filter_map(|(i, x)| {
                let centre = to * x.centre;
                let d = ball_box(&(centre.coords - other.middle), x.radius, &other.half);
                if d > prediction { apart = apart.min(d); None } else { Some((i as u32, centre)) }
            }).collect()
        };
        let ours = reaching(la, lb, &back);
        let theirs = reaching(lb, la, &rel);
        let turn = rel.rotation.to_rotation_matrix().into_inner();
        let mut old = std::mem::take(&mut self.leaves);
        let mut anew: Vec<ContactManifold<(), V>> = Vec::new();
        let mut limits: Vec<((u32, u32), f32)> = Vec::new();
        for &(i, _) in &ours {
            let x = &la.all[i as usize];
            let to_axes = x.axes.tr_mul(&turn);
            for &(j, centre) in &theirs {
                let y = &lb.all[j as usize];
                let to = x.axes.tr_mul(&(centre - x.centre));
                let mut d = ball_box(&to, y.radius, &x.half);
                if d <= prediction {
                    d = boxes_apart(&x.half, &y.half, &to, &(to_axes * y.axes), prediction);
                }
                if d > prediction {
                    apart = apart.min(d);
                    continue;
                }
                part(5, 1.);
                // The two can only touch inside the smaller one's ball.
                let (middle, radius) = if y.radius <= x.radius { (y.centre, y.radius) } else { (back * x.centre, x.radius) };
                let middle = middle.cast::<f64>();
                let kept = old.iter().position(|l| l.key == (i, j)).map(|k| old.swap_remove(k)).filter(|l| {
                    let turned = 2. * (l.at.rotation.inverse() * relative.rotation).imag().norm();
                    let moved = (relative * middle - l.at * middle).norm() + turned * f64::from(radius);
                    if l.points.is_empty() { moved + reach <= l.reach + bound } else { moved <= bound && reach <= l.reach + bound }
                });
                if let Some(l) = kept {
                    self.leaves.push(l);
                    continue;
                }
                let mut m = ContactManifold::with_data(i, j, ());
                m.subshape_pos1 = la.compound.then_some(x.pos);
                m.subshape_pos2 = lb.compound.then_some(y.pos);
                limits.push(((i, j), 0.02 - d));
                anew.push(m);
            }
        }
        let c1 = watch();
        part(0, c1 - c0);
        for m in &mut anew {
            // A tube has its own search.
            if na.get(&m.subshape1).is_some() || nb.get(&m.subshape2).is_some() {
                continue;
            }
            let (one, two) = (crate::collision::leaf(first, m.subshape1).unwrap(), crate::collision::leaf(second, m.subshape2).unwrap());
            let local = m.subshape_pos1.unwrap_or_default().inv_mul(&(rel * m.subshape_pos2.unwrap_or_default()));
            let clock = watch();
            crate::guarded::convex(&crate::hull_support::Dispatcher, &local, one.as_ref(), two.as_ref(), prediction, m);
            let kind = |s: &SharedShape| s.as_convex_polyhedron().map_or_else(|| if s.as_cuboid().is_some() { "box".into() } else { "cyl".to_string() }, |h| format!("hull{}", if h.points().len() > 100 { ">100" } else { "" }));
            tally(|| format!("convex {} {} {}", kind(one), kind(two), if m.points.is_empty() { "none" } else { "touch" }), watch() - clock);
        }
        drop_gjk_duplicates(&mut anew);
        let c2 = watch();
        part(1, c2 - c1);
        tube::refine(first, second, na, nb, &rel, prediction, &mut anew);
        let c3 = watch();
        part(2, c3 - c2);
        crate::face_normal::correct(first.as_ref(), second.as_ref(), &rel, prediction, &mut anew, &[],
            |s1, s2| na.get(&s1).is_some() || nb.get(&s2).is_some() || !na.end_clips(s1).is_empty() || !nb.end_clips(s2).is_empty());
        crate::face_normal::correct_poly(first.as_ref(), second.as_ref(), &rel, prediction, &mut anew);
        crate::face_clip::refine(first.as_ref(), second.as_ref(), &rel, prediction, &mut anew, &[]);
        crate::seam::fix(first.as_ref(), second.as_ref(), &rel, &mut anew);
        // The box and hull search now and then answers with a far side of a shape, or with a point of neither. No two
        // sub-shapes can overlap by more than their boxes do; the one-shot query decides instead then.
        for m in &mut anew {
            let limit = limits.iter().find(|l| l.0 == (m.subshape1, m.subshape2)).unwrap().1;
            if m.points.iter().all(|p| p.dist >= -limit) {
                continue;
            }
            m.points.clear();
            BAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (one, two) = (crate::collision::leaf(first, m.subshape1).unwrap(), crate::collision::leaf(second, m.subshape2).unwrap());
            let (pos1, pos2) = (m.subshape_pos1.unwrap_or_default(), rel * m.subshape_pos2.unwrap_or_default());
            let tube = na.get(&m.subshape1).is_some() || nb.get(&m.subshape2).is_some();
            let again = if tube { None } else { crate::guarded::contact(&pos1, one.as_ref(), &pos2, two.as_ref(), prediction) };
            if let Some(c) = again.filter(|c| c.dist >= -limit) {
                m.local_n1 = pos1.inverse_transform_vector(&c.normal1);
                m.local_n2 = pos2.inverse_transform_vector(&c.normal2);
                let none = rapier3d::parry::shape::PackedFeatureId::UNKNOWN;
                m.points.push(rapier3d::parry::query::TrackedContact::new(pos1.inverse_transform_point(&c.point1), pos2.inverse_transform_point(&c.point2), none, none, c.dist));
            } else {
                LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if crate::env_flag!("LEGOPHYS_DIAG_CONTACT_KINDS") {
                    eprintln!("LOST pair {a} {b} sub {} {} tube {tube} {:?} {:?} limit {limit} apart {:?}", m.subshape1, m.subshape2, one.shape_type(), two.shape_type(), again.map(|c| c.dist));
                }
            }
        }
        part(3, watch() - c3);
        part(6, anew.len() as f64);
        let friction = |sub: u32| if b < pieces { geometry.pair_friction(a, sub, b) } else { links.friction[b - pieces] };
        let c4 = watch();
        for m in &anew {
            let key = (m.subshape1, m.subshape2);
            let k = self.leaves.iter().rposition(|l| l.key == key).unwrap_or_else(|| {
                self.leaves.push(LeafPair { key, at: *relative, reach, points: Vec::new() });
                self.leaves.len() - 1
            });
            let pos1 = m.subshape_pos1.unwrap_or_default();
            let Some(normal) = Unit::try_new((pos1.rotation * m.local_n1).cast::<f64>(), 0.5) else { continue };
            for p in m.points.iter().filter(|p| p.dist <= prediction) {
                let one = (pos1 * p.local_p1).cast::<f64>();
                // The second point is placed so that the gap is the measured one.
                let two = relative.inverse_transform_point(&(one + *normal * f64::from(p.dist)));
                self.leaves[k].points.push(Known { on: [one, two], normal: *normal, friction: friction(m.subshape1), plane: 0, id: u32::MAX });
            }
        }
        let kept = std::mem::take(&mut self.points);
        self.points = choose(self.leaves.iter().flat_map(|l| l.points.iter().cloned()).collect(), relative, &kept, &mut self.next);
        // Nothing closer than `reach` was found among those that were looked at.
        self.apart = if self.leaves.is_empty() { f64::from(apart) } else { f64::from(apart).min(reach) };
        self.reach = reach;
        self.at = Some(*relative);
        part(4, watch() - c4);
        part(7, self.leaves.len() as f64);
    }
}

/// At most four points per plane and eight in all: the deepest, then always the one that widens the support most; last
/// tick's points come first while they are still among the found ones.
fn choose(mut found: Vec<Known>, relative: &Isometry3<f64>, kept: &[Known], next: &mut u32) -> Vec<Known> {
    let gap = |k: &Known| k.normal.dot(&(relative * k.on[1] - k.on[0]));
    found.sort_by(|a, b| gap(a).total_cmp(&gap(b)));
    let mut used = vec![false; kept.len()];
    for f in &mut found {
        let near = |k: &Known| (k.on[0] - f.on[0]).norm();
        let best = (0..kept.len()).filter(|&i| !used[i] && kept[i].normal.dot(&f.normal) > PLANE && near(&kept[i]) < SAME).min_by(|&i, &j| near(&kept[i]).total_cmp(&near(&kept[j])));
        if let Some(i) = best {
            used[i] = true;
            f.id = kept[i].id;
        }
    }
    let mut out: Vec<Known> = Vec::new();
    let mut plane = 0;
    while !found.is_empty() && out.len() < PER_PAIR {
        let lead = found[0].normal;
        let (mut here, rest): (Vec<Known>, Vec<Known>) = found.into_iter().partition(|k| k.normal.dot(&lead) > PLANE);
        found = rest;
        let from = out.len();
        while !here.is_empty() && out.len() < PER_PAIR && out.len() - from < PER_PLANE {
            let spread = |k: &Known| out[from..].iter().map(|o| (o.on[0] - k.on[0]).norm_squared()).fold(f64::INFINITY, f64::min);
            // A point much further away than the deepest carries nothing yet. Known points get a head start.
            let worth = |k: &Known| {
                let far = if out.len() == from { 1. } else { spread(k) };
                far * if k.id != u32::MAX { 2. } else { 1. } / (1. + (gap(k) - gap(&here[0])).max(0.) * 20.)
            };
            let i = if out.len() == from { 0 } else { (0..here.len()).max_by(|&i, &j| worth(&here[i]).total_cmp(&worth(&here[j]))).unwrap() };
            // Two points in the same place are one.
            if out.len() > from && spread(&here[i]) < 0.01 {
                break;
            }
            let mut k = here.remove(i);
            k.plane = plane;
            // The plane has one normal: the second point follows it at the same gap.
            let g = gap(&k);
            k.normal = lead;
            k.on[1] = relative.inverse_transform_point(&(k.on[0] + lead * g));
            if k.id == u32::MAX {
                k.id = *next;
                *next += 1;
            }
            out.push(k);
            if here.is_empty() {
                break;
            }
        }
        plane += 1;
    }
    out.sort_by_key(|k| (k.plane, k.id));
    out
}

/// LEGOPHYS_DIAG_FAST_CONTACTS=bound: run the finder beside the usual engine, change nothing, and print what it takes.
pub(crate) fn shadow(geometry: &Geometry, poses: &[Isometry3<f64>], robot: &arm::coupled::Robot) {
    static BOUND: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let Some(bound) = *BOUND.get_or_init(|| std::env::var("LEGOPHYS_DIAG_FAST_CONTACTS").ok().and_then(|s| s.parse().ok())) else { return };
    thread_local! { static STATE: std::cell::RefCell<(Option<Finder>, Vec<Touch>)> = const { std::cell::RefCell::new((None, Vec::new())) }; }
    STATE.with(|s| {
        let (finder, out) = &mut *s.borrow_mut();
        let finder = finder.get_or_insert_with(|| Finder::new(bound));
        let links = Links { shapes: robot.link_shapes(), poses: &robot.frames(), friction: std::array::from_fn(|i| robot.link_friction(i)) };
        let clock = busy();
        finder.find(geometry, poses, &links, out);
        let whole = busy() - clock;
        let c = finder.count;
        let deepest = out.iter().flat_map(|t| t.points[..t.count as usize].iter().map(|p| p.gap)).fold(0., f64::min);
        let x = PARTS.with(|p| p.replace([0.; 8]));
        eprintln!("PART {:.4} {:.4} {:.4} {:.4} {:.4} {} {} {}", x[0] * 1e3, x[1] * 1e3, x[2] * 1e3, x[3] * 1e3, x[4] * 1e3, x[5], x[6], x[7]);
        eprintln!("FAST {:.4} {:.4} {:.4} {:.4} {} {} {} {} {} {} {:.4}", whole * 1e3, c.sweep_s * 1e3, c.measure_s * 1e3, c.search_s * 1e3, c.near, c.measured, c.searched, c.touching, c.points, c.many, deepest);
    });
}
