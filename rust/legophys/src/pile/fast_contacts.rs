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

/// Contacts are reported from this gap on (mm), plus what the two can close within the tick, up to `FAR` (20 mm: 10 m/s).
/// Whatever is not reported before it touches is found inside the other piece a tick later.
pub(super) const MARGIN: f64 = 0.2;
const FAR: f64 = 20.;
/// Normals that differ by less than this (cosine) share a contact plane.
const PLANE: f64 = 0.98;
/// A point found anew within this distance (mm) of an old one is the old one.
const SAME: f64 = 0.5;
/// How far (mm) a cylinder may roll before its side is searched again. Rolling resistance has a lever of 0.01 mm only.
const ROLLED: f64 = 0.001;
/// What closes in on the table by more than this in a tick (mm; 250 mm/s) hands over every point within reach, not only four.
const QUICKLY: f64 = 0.5;
const PER_PLANE: usize = 4;
const PER_PAIR: usize = 8;
/// Points no more than this (mm) further away than the deepest touch or are about to. Where few of those chosen do, others are
/// added that widen the touching area by at least `WIDER` (mm).
const LEVEL: f64 = 0.03;
const WIDER: f64 = 1.;

#[cfg(feature = "python")]
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Saved {
    seen: Vec<((u32, u32), Seen)>,
    last: Vec<Isometry3<f64>>,
    tick: u32,
    bound: f64,
}

#[derive(Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Known {
    on: [Point3<f64>; 2],
    /// Seen from the first body.
    normal: V,
    friction: f64,
    plane: u8,
    id: u32,
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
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
#[derive(Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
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
    /// A cylinder's axis and radius: it can roll, and then its points must stay under the axis.
    round: Option<(Vector3<f32>, f32)>,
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
            Leaf { pos, centre: pos * b.center(), axes: pos.rotation.to_rotation_matrix().into_inner(), half, radius: half.norm(), round: s.as_cylinder().map(|c| (pos.rotation * Vector3::y(), c.radius)) }
        };
        let compound = shape.as_compound();
        let all = compound.map_or_else(|| vec![one(Isometry3::identity(), shape)], |c| c.shapes().iter().map(|(p, s)| one(*p, s)).collect());
        let whole = shape.compute_local_aabb();
        Leaves { all, compound: compound.is_some(), middle: whole.center().coords, half: whole.half_extents() }
    }
}

/// Whether a cylinder that touches with its side has rolled on since the two were searched: a point kept from then has turned
/// away with it, no longer lies under the axis, and the load on it drives the cylinder on (a rod rolled for ever).
fn rolled(l: &LeafPair, a: &Leaves, b: &Leaves, relative: &Isometry3<f64>) -> bool {
    let Some(k) = l.points.first() else { return false };
    let ends = [(&a.all[l.key.0 as usize], false), (&b.all[l.key.1 as usize], true)];
    ends.iter().any(|&(leaf, second)| leaf.round.is_some_and(|(axis, radius)| {
        let axis = axis.cast::<f64>();
        let (along, turn) = if second { (relative.rotation * axis, l.at.rotation.inverse() * relative.rotation) } else { (axis, relative.rotation * l.at.rotation.inverse()) };
        along.dot(&k.normal).abs() < 0.2 && 2. * turn.imag().dot(&axis).abs() * f64::from(radius) > ROLLED
    }))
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
    /// The pairs near each other in the last tick, in order.
    seen: Vec<((u32, u32), Seen)>,
    last: Vec<Isometry3<f64>>,
    /// Where all were one tick before, for a second search in the same tick.
    prior: Vec<Isometry3<f64>>,
    leaves: Vec<Leaves>,
    /// The arm's links, thinned.
    thin: Vec<SharedShape>,
    tick: u32,
    /// Largest relative motion (mm) before a pair is searched again.
    pub bound: f64,
    pub count: Count,
    /// Only what overlaps is asked for (true: and only of the arm's links): the other pairs are left out.
    overlaps_of: Option<bool>,
}

/// How much of a printed part (mm) its thinned hull may leave out (LEGOPHYS_CONTACT_THIN; 0: whole hulls).
/// At 0.03 the finger's normal on a corner was 2 degrees off, at 0.01 it is exact to 0.1 degrees (bench/contact_truth.py).
fn most_left_out() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("LEGOPHYS_CONTACT_THIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.01))
}

/// A hull with thousands of corners (the arm's printed parts), with only those that shape it by more than that.
fn thinned(shape: &SharedShape) -> SharedShape {
    if let Some(c) = shape.as_compound() {
        return SharedShape::compound(c.shapes().iter().map(|(p, s)| (*p, thinned(s))).collect());
    }
    let Some(hull) = shape.as_convex_polyhedron().filter(|h| h.points().len() > 100 && most_left_out() > 0.) else { return shape.clone() };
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
        let mut furthest = vec![(most_left_out(), usize::MAX); faces.len()];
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

/// Timing report only (LEGOPHYS_DIAG_CONTACT_PARTS): when each thread began, and how long each pair took.
static STARTS: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());
static JOBS: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());

impl Finder {
    /// How many bodies the last search saw.
    pub fn bodies(&self) -> usize {
        self.last.len()
    }

    /// The arm's links as they are searched.
    pub fn thin(&self) -> &[SharedShape] {
        &self.thin
    }

    /// What the next ticks depend on, in a fixed order, and back. Boxes and thinned hulls follow from the shapes.
    #[cfg(feature = "python")]
    pub fn save(&self) -> Saved {
        Saved { seen: self.seen.clone(), last: self.last.clone(), tick: self.tick, bound: self.bound }
    }
    #[cfg(feature = "python")]
    pub fn load(saved: Saved) -> Self {
        Finder { seen: saved.seen, last: saved.last, tick: saved.tick, ..Self::new(saved.bound) }
    }

    pub fn new(bound: f64) -> Self {
        Finder { bound, ..Default::default() }
    }

    /// What reaches into what at these poses, searched from nothing: of pieces and links, or only of the links with the rest.
    /// Kept from the query before are only the boxes and thinned hulls, which follow from the shapes; building them for 130
    /// pieces took 6 ms, more than the step.
    pub fn query(geometry: &Geometry, poses: &[Isometry3<f64>], links: &Links, only_links: bool, out: &mut Vec<Touch>) {
        thread_local! { static LAST: std::cell::RefCell<(Vec<SharedShape>, Finder)> = std::cell::RefCell::default(); }
        LAST.with(|last| {
            let (shapes, finder) = &mut *last.borrow_mut();
            let now = || (0..poses.len()).map(|i| geometry.shape(i)).chain(links.shapes);
            // The shapes are held here, so an equal address is the same shape.
            if shapes.len() != now().count() || !shapes.iter().zip(now()).all(|(a, b)| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                *finder = Finder::new(0.);
                *shapes = now().cloned().collect();
            }
            finder.last.clear();
            finder.seen.clear();
            finder.overlaps_of = Some(only_links);
            finder.find(geometry, poses, links, None, out);
        });
    }

    /// `ways`: the search is done again within the tick, for bodies that were found to move farther than it looked: how far each
    /// goes in this tick (mm; 0 or missing: as before). It only widens: what the first search handed over is handed over again.
    pub fn find(&mut self, geometry: &Geometry, poses: &[Isometry3<f64>], links: &Links, ways: Option<&[f64]>, out: &mut Vec<Touch>) {
        let way = |i: usize| ways.and_then(|w| w.get(i)).copied().unwrap_or(0.);
        let clock = busy();
        out.clear();
        self.tick = self.tick.wrapping_add(1);
        let pieces = poses.len();
        let all: Vec<Isometry3<f64>> = poses.iter().chain(links.poses).copied().collect();
        if self.last.len() != all.len() {
            self.last.clone_from(&all);
            self.seen.clear();
        } else if ways.is_some() && self.prior.len() == all.len() {
            // The same tick again: it began where the first search began.
            std::mem::swap(&mut self.last, &mut self.prior);
        }
        if self.leaves.len() != all.len() {
            self.thin = links.shapes.iter().map(thinned).collect();
        }
        let thin = std::mem::take(&mut self.thin);
        let whole_links = links;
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
            ((now.translation.vector - before.translation.vector).norm() + turn * f64::from(2. * boxes[i].half_extents().norm())).max(way(i))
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
        if let Some(of_links) = self.overlaps_of {
            near.retain(|&(a, b)| (b >= pieces || !of_links) && boxes[a].loosened(0.01).intersects(&boxes[b]));
        }
        near.sort_unstable();
        let mut count = Count { near: near.len(), sweep_s: busy() - clock, ..Default::default() };
        // Which pairs need a search, then the searches, each on its own and on several threads if there are many, then the
        // contacts in the order of the pairs: the same whatever the number of threads.
        struct Job { pair: (usize, usize), relative: Isometry3<f64>, reach: f64, seen: Seen }
        let mut anew: Vec<std::sync::Mutex<Job>> = Vec::new();
        let mut found: Vec<Option<usize>> = Vec::with_capacity(near.len());
        let mut reaches: Vec<f64> = Vec::with_capacity(near.len());
        let mut before = std::mem::replace(&mut self.seen, Vec::with_capacity(near.len())).into_iter().peekable();
        for &(a, b) in &near {
            let key = (a as u32, b as u32);
            while before.next_if(|s| s.0 < key).is_some() {}
            self.seen.push(before.next_if(|s| s.0 == key).unwrap_or_else(|| (key, Seen::default())));
            let seen = &mut self.seen.last_mut().unwrap().1;
            seen.tick = self.tick;
            let relative = all[a].inv_mul(&all[b]);
            let most = pace[a] + pace[b];
            let (middle, radius) = region(&boxes[a], &boxes[b], (MARGIN + most).min(FAR));
            let middle = all[b].inverse_transform_point(&middle);
            // What counts is how fast the two move against each other where they can touch: pieces that are dragged along
            // together do not close in on each other.
            let before = self.last[a].inv_mul(&self.last[b]);
            let turn = 2. * (before.rotation.inverse() * relative.rotation).imag().norm();
            let closing = (relative * middle - before * middle).norm() + turn * radius;
            let reach = (MARGIN + closing.min(most).max(way(a) + way(b))).min(FAR);
            reaches.push(reach);
            let old = seen.at.is_some_and(|at| {
                let turn = 2. * (at.rotation.inverse() * relative.rotation).imag().norm();
                let moved = (relative * middle - at * middle).norm() + turn * radius;
                if seen.points.is_empty() { moved + reach <= seen.apart } else { moved <= self.bound && reach <= seen.reach + self.bound && !seen.leaves.iter().any(|l| rolled(l, &self.leaves[a], &self.leaves[b], &relative)) }
            });
            found.push((!old).then_some(anew.len()));
            if !old {
                anew.push(Job { pair: (a, b), relative, reach, seen: std::mem::take(seen) }.into());
            }
        }
        count.searched = anew.len();
        count.measured = near.len() - anew.len();
        let (bound, leaves) = (self.bound, &self.leaves);
        let clock2 = busy();
        // The longest first, so that the threads finish together.
        let mut turns: Vec<usize> = (0..anew.len()).collect();
        if threads() > 1 {
            let size: Vec<usize> = anew.iter_mut().map(|j| { let (a, b) = j.get_mut().unwrap().pair; leaves[a].all.len() * leaves[b].all.len() }).collect();
            turns.sort_by_key(|&i| std::cmp::Reverse(size[i]));
        }
        let started = std::time::Instant::now();
        let parts = crate::env_flag!("LEGOPHYS_DIAG_CONTACT_PARTS");
        let begin = || {
            tube::QUICK.with(|q| q.set(true));
            if parts { STARTS.lock().unwrap().push(started.elapsed().as_secs_f64()); }
        };
        crate::helpers::each(if anew.len() < 8 { 1 } else { threads() }, anew.len(), begin, |i| {
            let from = parts.then(std::time::Instant::now);
            let job = &mut *anew[turns[i]].lock().unwrap();
            let clock = watch();
            let b = job.pair.1;
            job.seen.search(geometry, links, job.pair, pieces, leaves, &job.relative, job.reach + bound, bound);
            if let Some(from) = from { JOBS.lock().unwrap().push(from.elapsed().as_secs_f64()); }
            tally(|| format!("pair {}", if b >= pieces { format!("link {}", b - pieces) } else if job.pair.0 == 0 { "table".into() } else { "pieces".into() }), watch() - clock);
        });
        tube::QUICK.with(|q| q.set(false));
        let searching = busy() - clock2;
        for (((&(a, b), at), &reach), (_, seen)) in near.iter().zip(&found).zip(&reaches).zip(&mut self.seen) {
            if let Some(k) = at {
                *seen = std::mem::take(&mut anew[*k].get_mut().unwrap().seen);
            }
            let from = out.len();
            seen.measure(&all, (a, b), [centre(geometry, a, pieces), centre(geometry, b, pieces)], reach, out);
            if a == 0 && (way(b) > 0. || reach > MARGIN + QUICKLY) {
                seen.measure_rest(&all, (a, b), [centre(geometry, a, pieces), centre(geometry, b, pieces)], reach, out);
            }
            let points: usize = out[from..].iter().map(|t| t.count as usize).sum();
            count.points += points;
            count.touching += usize::from(points > 0);
            count.many += usize::from(points > PER_PLANE);
        }
        self.prior = std::mem::replace(&mut self.last, all);
        count.search_s = searching;
        count.measure_s = busy() - clock - count.sweep_s - searching;
        self.count = count;
        self.thin = thin;
        if crate::env_flag!("LEGOPHYS_DIAG_CONTACT_PARTS") {
            thread_local! { static SUM: std::cell::Cell<[f64; 6]> = const { std::cell::Cell::new([0.; 6]) }; }
            let c = &self.count;
            let sum = SUM.with(|s| { let mut x = s.get(); for (x, y) in x.iter_mut().zip([c.sweep_s, c.search_s, c.measure_s, c.near as f64, c.searched as f64, 1.]) { *x += y; } s.set(if x[5] >= 100. { [0.; 6] } else { x }); x });
            if sum[5] >= 100. {
                eprintln!("FINDER per tick, us: sweep {:.0} searches {:.0} pairs and measuring {:.0} | near {:.0} searched {:.0}", sum[0] * 1e4, sum[1] * 1e4, sum[2] * 1e4, sum[3] / 100., sum[4] / 100.);
                let take = |x: &std::sync::Mutex<Vec<f64>>| { let mut x = std::mem::take(&mut *x.lock().unwrap()); x.sort_by(f64::total_cmp); x.iter().map(|x| x * 1e6).collect::<Vec<_>>() };
                let (starts, jobs) = (take(&STARTS), take(&JOBS));
                let at = |x: &[f64], q: f64| x.get(((x.len() as f64 - 1.) * q) as usize).copied().unwrap_or(0.);
                eprintln!("   threads that came {:.1} per tick, after us: half {:.0} 75% {:.0} 95% {:.0} | jobs us: sum {:.0} per tick, half {:.0} 99% {:.0} longest {:.0}", starts.len() as f64 / 100., at(&starts, 0.5), at(&starts, 0.75), at(&starts, 0.95),
                    jobs.iter().sum::<f64>() / 100., at(&jobs, 0.5), at(&jobs, 0.99), at(&jobs, 1.));
            }
        }
        tally_tick();
        if (self.tick % 10 == 0 || (self.tick > 1 && crate::env_flag!("LEGOPHYS_DIAG_CONTACT_EACH"))) && crate::env_flag!("LEGOPHYS_DIAG_CONTACT_CHECK") {
            check(geometry, poses, whole_links, out);
        }
    }
}

/// Processor time of this thread (s): other programs on the machine do not count.
pub(crate) fn busy() -> f64 {
    #[repr(C)]
    struct Time { s: i64, ns: i64 }
    extern "C" { fn clock_gettime(clock: i32, time: *mut Time) -> i32; }
    let mut t = Time { s: 0, ns: 0 };
    // SAFETY: the call fills the struct it is given; on Linux 3 is CLOCK_THREAD_CPUTIME_ID and 1 is CLOCK_MONOTONIC.
    unsafe { clock_gettime(if crate::env_flag!("LEGOPHYS_DIAG_WALL") { 1 } else { 3 }, &mut t) };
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

    /// After `measure`: all the other points that were found too, each on its own. A piece that spins at 100 rad/s after an impact
    /// strikes with a corner that is none of the four chosen ones, and was then found over 1 mm deep.
    fn measure_rest(&mut self, all: &[Isometry3<f64>], (a, b): (usize, usize), centres: [Point3<f64>; 2], reach: f64, out: &mut Vec<Touch>) {
        let (pa, pb) = (&all[a], &all[b]);
        let mut given: Vec<Point3<f64>> = self.points.iter().map(|k| k.on[0]).collect();
        // The lowest first: of two corners over the same place on the table only the lower one can strike.
        let mut rest: Vec<(f64, &Known)> = self.leaves.iter().flat_map(|l| &l.points).map(|k| ((pa.rotation * k.normal).dot(&(pb * k.on[1] - pa * k.on[0])), k)).filter(|r| r.0 <= reach).collect();
        rest.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (gap, k) in rest {
            if given.iter().any(|g| (g - k.on[0]).norm_squared() < 0.01) {
                continue;
            }
            let (x, y) = (pa * k.on[0], pb * k.on[1]);
            let normal = pa.rotation * k.normal;
            given.push(k.on[0]);
            let middle = x + (y - x) * 0.5;
            let mut touch = Touch { pair: [a as u32, b as u32], normal, friction: k.friction, count: 1, points: [Spot::default(); PER_PLANE] };
            touch.points[0] = Spot { arms: [middle - pa * centres[0], middle - pb * centres[1]], gap, id: self.next };
            self.next += 1;
            out.push(touch);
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
        // What lies on a face of the table: calculated, not searched.
        let mut laid: Vec<ContactManifold<(), V>> = Vec::new();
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
                    let turned = 2. * (l.at.rotation.inverse() * relative.rotation).imag().norm() * f64::from(radius);
                    let step = relative * middle - l.at * middle;
                    let Some(k) = l.points.first() else { return step.norm() + turned + reach <= l.reach + bound };
                    // Sliding along the contact keeps corners and faces the same: the points stay good for longer than
                    // while the two turn or part.
                    let across = k.normal.dot(&step).abs() + turned;
                    across <= bound && (step - k.normal * k.normal.dot(&step)).norm() + turned <= slide() && reach <= l.reach + bound && !rolled(l, la, lb, relative)
                });
                if let Some(l) = kept {
                    self.leaves.push(l);
                    continue;
                }
                let mut m = ContactManifold::with_data(i, j, ());
                m.subshape_pos1 = la.compound.then_some(x.pos);
                m.subshape_pos2 = lb.compound.then_some(y.pos);
                limits.push(((i, j), 0.02 - d));
                if a == 0 && nb.end_clips(j).is_empty() && on_face(crate::collision::leaf(first, i).unwrap(), crate::collision::leaf(second, j).unwrap(), &x.pos.inv_mul(&(rel * y.pos)), &x.pos.inverse_transform_point(&centre), prediction, &mut m) {
                    laid.push(m);
                    continue;
                }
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
        anew.append(&mut laid);
        // The box and hull search now and then answers with a far side of a shape, or with a point of neither. No two
        // sub-shapes can overlap by more than their boxes do; the one-shot query decides instead then. Where that fails too,
        // nothing is known: these are asked again in the next tick, not remembered as apart.
        let mut lost: Vec<(u32, u32)> = Vec::new();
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
                lost.push((m.subshape1, m.subshape2));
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
                self.leaves.push(LeafPair { key, at: *relative, reach: if lost.contains(&key) { f64::NEG_INFINITY } else { reach }, points: Vec::new() });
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
        self.points = choose(if a == 0 { near_first() } else { f64::NEG_INFINITY }, self.leaves.iter().flat_map(|l| l.points.iter().cloned()).collect(), relative, &kept, &mut self.next);
        if a == 0 && crate::env_flag!("LEGOPHYS_DIAG_CONTACT_CHOICE") {
            let show = |k: &Known| { let y = k.on[1]; format!("({:.2} {:.2} {:.2} gap {:.4} id {} plane {})", y.x, y.y, y.z, k.normal.dot(&(relative * k.on[1] - k.on[0])), k.id as i32, k.plane) };
            eprintln!("CHOICE {b} reach {reach:.3} from {} -> {}", self.leaves.iter().flat_map(|l| l.points.iter().map(show)).collect::<Vec<_>>().join(" "), self.points.iter().map(show).collect::<Vec<_>>().join(" "));
        }
        // Nothing closer than `reach` was found among those that were looked at.
        self.apart = if self.leaves.is_empty() { f64::from(apart) } else { f64::from(apart).min(reach) };
        self.reach = reach;
        self.at = lost.is_empty().then_some(*relative);
        part(4, watch() - c4);
        part(7, self.leaves.len() as f64);
    }
}

/// The contact of a sub-shape (`local`: its pose in the box's frame, `centre`: its middle there) that lies over a face of a box:
/// every corner near the face, and of a cylinder or tube its lowest points and those a quarter turn on at both rims. False where
/// it reaches over the face's sides or has its middle inside: then it must be searched. A search against the table, 80 cm wide,
/// is wrong by 0.02 to 0.1 mm in one of 150 poses of a small tube, and may see nothing; one point under a large plate lets it rock.
fn on_face(face: &SharedShape, shape: &SharedShape, local: &Isometry3<f32>, centre: &Point3<f32>, prediction: f32, m: &mut ContactManifold<(), V>) -> bool {
    let Some(half) = face.as_cuboid().map(|c| c.half_extents) else { return false };
    let k = (centre.coords.abs() - half).imax();
    let side = centre[k].signum();
    if side * centre[k] <= half[k] {
        return false;
    }
    let normal = Vector3::ith(k, side);
    let away = local.inverse_transform_vector(&-normal);
    let mut near = Vec::new();
    let mut inside = true;
    let mut take = |p: Point3<f32>| {
        let at = local * p;
        let gap = side * at[k] - half[k];
        if gap <= prediction {
            inside &= (0..3).all(|j| j == k || at[j].abs() <= half[j]);
            near.push((gap, at, p));
        }
    };
    if let Some(h) = shape.as_convex_polyhedron() {
        h.points().iter().copied().for_each(&mut take);
    } else if let Some(c) = shape.as_cuboid() {
        (0..8).for_each(|i| take(Point3::from(c.half_extents.zip_map(&Vector3::new(i & 1, i >> 1 & 1, i >> 2 & 1), |h, s| if s == 0 { h } else { -h }))));
    } else if let Some(c) = shape.as_cylinder() {
        let down = Unit::try_new(Vector3::new(away.x, 0., away.z), 1e-6).map_or(Vector3::x(), Unit::into_inner) * c.radius;
        let across = Vector3::y().cross(&down);
        for h in [-c.half_height, c.half_height] {
            [down, across, -across, -down].iter().for_each(|r| take(Point3::from(r + Vector3::y() * h)));
        }
    } else {
        return false;
    }
    if !inside {
        return false;
    }
    let none = rapier3d::parry::shape::PackedFeatureId::UNKNOWN;
    (m.local_n1, m.local_n2) = (normal, away);
    m.points = near.into_iter().map(|(gap, mut at, p)| { at[k] = side * half[k]; rapier3d::parry::query::TrackedContact::new(at, p, none, none, gap) }).collect();
    true
}

/// At most four points per plane and eight in all: the deepest, then always the one that widens the support most; last
/// tick's points come first while they are still among the found ones.
fn choose(near_first: f64, found: Vec<Known>, relative: &Isometry3<f64>, kept: &[Known], next: &mut u32) -> Vec<Known> {
    let mut found: Vec<(f64, Known)> = found.into_iter().map(|k| (k.normal.dot(&(relative * k.on[1] - k.on[0])), k)).collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used = vec![false; kept.len()];
    for (_, f) in &mut found {
        let best = (0..kept.len()).filter(|&i| !used[i]).map(|i| (i, (kept[i].on[0] - f.on[0]).norm())).filter(|&(i, near)| near < SAME && kept[i].normal.dot(&f.normal) > PLANE).min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, _)) = best {
            used[i] = true;
            f.id = kept[i].id;
        }
    }
    let mut out: Vec<Known> = Vec::new();
    let mut plane = 0;
    while !found.is_empty() && out.len() < PER_PAIR {
        let lead = found[0].1.normal;
        let (mut here, rest): (Vec<_>, Vec<_>) = found.into_iter().partition(|(_, k)| k.normal.dot(&lead) > PLANE);
        found = rest;
        let from = out.len();
        let deepest = here[0].0;
        // How far (squared) each is from the nearest that was chosen.
        let mut spread = vec![f64::INFINITY; here.len()];
        while !here.is_empty() && out.len() < PER_PAIR && out.len() - from < PER_PLANE {
            let mut i = 0;
            if out.len() > from {
                // A point much further away than the deepest carries nothing yet. Known points get a head start.
                let worth = |(gap, k): &(f64, Known), far: f64| {
                    // Those that can touch before the next search come first, however wide the others stand: the thin ends of a
                    // pin that lies on its collar hang 0.15 mm above the table and must not take the places of the collar's corners.
                    let first = if far >= 0.01 && gap - deepest <= near_first { 1e6 } else { 1. };
                    first * far * if k.id != u32::MAX { 2. } else { 1. } / (1. + (gap - here[0].0).max(0.) * 20.)
                };
                i = here.iter().zip(&spread).map(|(k, &far)| worth(k, far)).enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
                // Two points in the same place are one.
                if spread[i] < 0.01 {
                    break;
                }
            }
            let (g, mut k) = here.remove(i);
            spread.remove(i);
            for (far, (_, other)) in spread.iter_mut().zip(&here) {
                *far = far.min((k.on[0] - other.on[0]).norm_squared());
            }
            k.plane = plane;
            // The plane has one normal: the second point follows it at the same gap.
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
        // The wide ones may all hang in the air, and the piece stand on corners close together. Handing over only the deepest
        // of those makes the support jump from one to the next as the piece tips. So where fewer than three touch, up to four
        // do with those that widen what touches; the added ones are a plane of their own.
        let touching = |k: &Known| k.normal.dot(&(relative * k.on[1] - k.on[0])) <= deepest + LEVEL;
        let mut stands = out[from..].iter().filter(|k| touching(k)).count();
        if stands >= 3 {
            continue;
        }
        here.retain(|(g, _)| *g <= deepest + LEVEL);
        let across = if lead.x.abs() < 0.6 { Vector3::x() } else { Vector3::y() }.cross(&lead).normalize();
        let along = lead.cross(&across);
        let sides: [Vector3<f64>; 16] = std::array::from_fn(|i| { let a = i as f64 * std::f64::consts::TAU / 16.; across * a.cos() + along * a.sin() });
        let mut reached = sides.map(|s| out[from..].iter().filter(|k| touching(k)).map(|k| s.dot(&k.on[0].coords)).fold(f64::NEG_INFINITY, f64::max));
        let extra = out.len();
        while out.len() < PER_PAIR && stands < PER_PLANE {
            let beyond = |k: &Known| sides.iter().zip(&reached).map(|(s, r)| s.dot(&k.on[0].coords) - r).fold(f64::NEG_INFINITY, f64::max) * if k.id != u32::MAX { 1.5 } else { 1. };
            let Some((i, far)) = here.iter().map(|(_, k)| beyond(k)).enumerate().max_by(|a, b| a.1.total_cmp(&b.1)) else { break };
            if far < WIDER {
                break;
            }
            let (g, mut k) = here.swap_remove(i);
            for (s, r) in sides.iter().zip(&mut reached) {
                *r = r.max(s.dot(&k.on[0].coords));
            }
            (k.plane, k.normal) = (plane, lead);
            stands += 1;
            k.on[1] = relative.inverse_transform_point(&(k.on[0] + lead * g));
            if k.id == u32::MAX {
                k.id = *next;
                *next += 1;
            }
            out.push(k);
        }
        plane += u8::from(out.len() > extra);
    }
    out.sort_by_key(|k| (k.plane, k.id));
    out
}

/// How much further away than the deepest (mm) points on the table may be to be chosen first (LEGOPHYS_CONTACT_NEAR_FIRST,
/// e.g. 0.1). Off: only width and gap count. It calmed a pin that rattled for want of rolling resistance, but takes from
/// a tile pressed at its rim the wide points that keep it from tipping.
fn near_first() -> f64 {
    static N: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LEGOPHYS_CONTACT_NEAR_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(f64::NEG_INFINITY))
}

#[cfg(test)]
mod choice_tests {
    use super::*;

    /// A plate whose far end stands on one of three corners close together, as met in a settled pile, and hangs elsewhere.
    #[test]
    fn corners_close_together_that_may_all_carry_are_handed_over() {
        let known = |x: f64, y: f64, gap: f64| Known { on: [Point3::new(x, y, 0.), Point3::new(x, y, gap)], normal: Vector3::z(), friction: 1., plane: 0, id: u32::MAX };
        let at = Isometry3::identity();
        let has = |out: &[Known], x: f64, y: f64| out.iter().any(|k| (k.on[0] - Point3::new(x, y, 0.)).norm() < 1e-9);
        let end = |a: f64, b: f64, c: f64| vec![known(32., -7.44, a), known(32., -5.27, b), known(29.23, -9.6, c), known(28.5, 0., 0.09), known(-3.01, -9.6, 0.21), known(15.68, 0., 0.15), known(-8.8, -9.6, 0.29)];
        let mut next = 0;
        let first = choose(f64::NEG_INFINITY, end(-0.015, -0.006, -0.004), &at, &[], &mut next);
        let then = choose(f64::NEG_INFINITY, end(-0.006, -0.011, 0.002), &at, &first, &mut next);
        for out in [&first, &then] {
            assert!(has(out, 32., -7.44) && has(out, 32., -5.27) && has(out, 29.23, -9.6), "{:?}", out.iter().map(|k| k.on[0]).collect::<Vec<_>>());
            assert!(out.len() <= PER_PAIR && out.iter().filter(|k| k.plane == 0).count() == PER_PLANE);
        }
        // The same corners keep their names, so what they carried goes on.
        let id = |out: &[Known]| out.iter().find(|k| (k.on[0].x, k.on[0].y) == (32., -5.27)).unwrap().id;
        assert_eq!(id(&first), id(&then));
        // A face that lies flat has all it needs in its four corners.
        let flat = (0..25).map(|i| known(f64::from(i % 5) * 4., f64::from(i / 5) * 4., 0.)).collect();
        assert_eq!(choose(f64::NEG_INFINITY, flat, &at, &[], &mut next).len(), PER_PLANE);
    }

    #[test]
    fn a_spinning_piece_hands_over_every_corner_that_can_strike() {
        // A plate with many corners just above the table: at rest four of them, spinning fast all.
        let corners: Vec<_> = (0..24).flat_map(|i| { let a = i as f32 * std::f32::consts::TAU / 24.; [Point3::new(30. * a.cos(), 30. * a.sin(), 1.), Point3::new(30. * a.cos(), 30. * a.sin(), -1.)] }).collect();
        let (table, shape) = (SharedShape::cuboid(500., 500., 10.), SharedShape::convex_hull(&corners).unwrap());
        let geometry = Geometry { table: &table, shape: &shape, annuli: &crate::collision::SOLID, center: Point3::origin(), inertia: M::identity(), parts: &[], static_friction: &[], table_annuli: &crate::collision::SOLID };
        let links = Links { shapes: &[], poses: &[], friction: [0.; 6] };
        let at = |tilt: f64| [Isometry3::identity(), Isometry3::new(Vector3::new(0., 0., 11.1), Vector3::x() * tilt)];
        let (mut finder, mut out) = (Finder::new(0.1), Vec::new());
        let ids = |out: &[Touch]| { let mut x: Vec<u32> = out.iter().flat_map(|t| t.points[..t.count as usize].iter().map(|p| p.id)).collect(); let n = x.len(); x.sort(); x.dedup(); assert_eq!(x.len(), n); n };
        for _ in 0..2 { finder.find(&geometry, &at(0.), &links, None, &mut out); }
        assert_eq!(ids(&out), 4);
        finder.find(&geometry, &at(0.05), &links, None, &mut out);
        // With the lower corners, not their twins on top.
        for (tilt, before) in [(0.05, None), (0.001, Some(0.1))] {
            if let Some(t) = before { finder.find(&geometry, &at(t), &links, None, &mut out); finder.find(&geometry, &at(tilt), &links, None, &mut out); }
            assert_eq!(ids(&out), 24);
            for i in 0..24 {
                let low = at(tilt)[1] * corners[2 * i + 1].cast::<f64>();
                assert!(out.iter().flat_map(|t| &t.points[..t.count as usize]).any(|p| (p.gap - (low.z - 10.)).abs() < 1e-3 && ((p.arms[1].y + at(tilt)[1].translation.y) - low.y).abs() < 1e-3), "corner {i} at tilt {tilt} is missing");
            }
        }
    }

    #[test]
    fn what_lies_over_the_table_has_the_gap_it_has() {
        let table = SharedShape::cuboid(400., 400., 10.);
        let hull: Vec<_> = (0..8).map(|i| Point3::new(if i & 1 == 0 { 5f32 } else { -5. }, if i & 2 == 0 { 2. } else { -2. }, if i & 4 == 0 { 1. } else { -1. })).collect();
        let mut seed = 7u32;
        let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1u32 << 24) as f32 };
        for k in 0..30000 {
            let turn = rapier3d::na::UnitQuaternion::from_euler_angles(random() * 6.28, random() * 6.28, random() * 6.28);
            let gap = random() * 0.6 - 0.1;
            let up = turn.inverse() * Vector3::z();
            let (shape, low) = match k % 3 {
                0 => (SharedShape::cylinder(0.8, 2.4), 0.8 * up.y.abs() + 2.4 * up.x.hypot(up.z)),
                1 => (SharedShape::cuboid(5., 2., 1.), up.abs().dot(&Vector3::new(5., 2., 1.))),
                _ => (SharedShape::convex_hull(&hull).unwrap(), up.abs().dot(&Vector3::new(5., 2., 1.))),
            };
            let at = Isometry3::from_parts(Vector3::new(random() * 200. - 100., random() * 200. - 100., 10. + gap + low).into(), turn);
            let mut m = ContactManifold::with_data(0, 0, ());
            assert!(on_face(&table, &shape, &at, &(at * Point3::origin()), 1., &mut m));
            let found = m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
            assert!((found - gap).abs() < 1e-3, "{k}: {found} instead of {gap}");
        }
        // Over the edge of the table it must be searched.
        let mut m = ContactManifold::with_data(0, 0, ());
        let at = Isometry3::translation(400., 0., 10.9);
        assert!(!on_face(&table, &SharedShape::cylinder(0.8, 2.4), &at, &(at * Point3::origin()), 3., &mut m));
    }

    #[test]
    fn the_points_of_a_rolling_rod_stay_under_its_axis() {
        // A rod of 1 mm radius rolls 0.02 mm per tick over the table, about its own axis (y).
        let (table, shape) = (SharedShape::cuboid(500., 500., 10.), SharedShape::cylinder(3.6, 1.));
        let geometry = Geometry { table: &table, shape: &shape, annuli: &crate::collision::SOLID, center: Point3::origin(), inertia: M::identity(), parts: &[], static_friction: &[], table_annuli: &crate::collision::SOLID };
        let links = Links { shapes: &[], poses: &[], friction: [0.; 6] };
        let (mut finder, mut out) = (Finder::new(0.1), Vec::new());
        for k in 0..60 {
            let x = 0.02 * f64::from(k);
            let poses = [Isometry3::identity(), Isometry3::new(Vector3::new(x, 0., 11.), Vector3::y() * x)];
            finder.find(&geometry, &poses, &links, None, &mut out);
            let points: Vec<_> = out.iter().flat_map(|t| &t.points[..t.count as usize]).collect();
            assert!(!points.is_empty());
            for p in points {
                assert!(p.arms[1].x.abs() < 0.004, "tick {k}: {:.4} mm from under the axis", p.arms[1].x);
            }
        }
    }

    #[test]
    fn a_second_search_in_a_tick_looks_as_far_as_told_and_loses_nothing() {
        // One box rests 2.6 mm above the table, another falls towards the table by 1 mm per tick from 0.9 mm above it.
        let (table, shape) = (SharedShape::cuboid(500., 500., 10.), SharedShape::cuboid(8., 8., 4.));
        let geometry = Geometry { table: &table, shape: &shape, annuli: &crate::collision::SOLID, center: Point3::origin(), inertia: M::identity(), parts: &[], static_friction: &[], table_annuli: &crate::collision::SOLID };
        let links = Links { shapes: &[], poses: &[], friction: [0.; 6] };
        let at = |x: f64, gap: f64| Isometry3::translation(x, 0., 14. + gap);
        let (before, now) = ([Isometry3::identity(), at(0., 2.6), at(50., 1.9)], [Isometry3::identity(), at(0., 2.6), at(50., 0.9)]);
        let count = |out: &[Touch], b: u32| out.iter().filter(|t| t.pair == [0, b]).map(|t| t.count).sum::<u8>();
        let (mut finder, mut out) = (Finder::new(0.1), Vec::new());
        finder.find(&geometry, &before, &links, None, &mut out);
        finder.find(&geometry, &now, &links, None, &mut out);
        assert_eq!((count(&out, 1), count(&out, 2)), (0, 4));
        // Now something hits the resting one: it will go 5 mm in this tick.
        for _ in 0..2 {
            finder.find(&geometry, &now, &links, Some(&[0., 5.]), &mut out);
            assert_eq!((count(&out, 1), count(&out, 2)), (4, 4));
        }
        // The next tick is an ordinary one again.
        finder.find(&geometry, &now, &links, None, &mut out);
        assert_eq!(count(&out, 1), 0);
    }

    #[test]
    fn corners_about_to_land_come_before_wide_ones_that_hang_above() {
        // A pin on its collar: two corners carry, two are 0.01 mm up, the thin ends 0.15 mm.
        let at = |x: f64, y: f64, gap: f64, id: u32| Known { on: [Point3::new(x, y, 0.), Point3::new(x, y, gap)], normal: Vector3::z(), friction: 1., plane: 0, id };
        let found = || vec![at(-10.4, 0.6, 0.159, u32::MAX), at(10.4, 0.6, 0.164, u32::MAX), at(-2.4, 0.67, -0.004, u32::MAX), at(2.4, 0.67, -0.008, u32::MAX), at(-2.4, 1.35, 0.014, u32::MAX), at(2.4, 1.35, 0.01, u32::MAX)];
        // Even where the ends had places before.
        let kept = [at(-10.4, 0.6, 0.159, 1), at(10.4, 0.6, 0.164, 2)];
        let out = choose(0.1, found(), &Isometry3::identity(), &kept, &mut 3);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|k| k.on[0].x.abs() < 3.), "{:?}", out.iter().map(|k| k.on[0]).collect::<Vec<_>>());
        // Without anything nearer the ends still fill the places.
        let out = choose(0.1, found().into_iter().take(4).collect(), &Isometry3::identity(), &[], &mut 3);
        assert_eq!(out.len(), 4);
    }
}

/// LEGOPHYS_DIAG_FAST_CONTACTS=bound: run the finder beside the usual engine, change nothing, and print what it takes.
/// How far (mm) two sub-shapes may slide along their contact before they are searched again.
fn slide() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_CONTACT_SLIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3))
}

/// On how many threads pairs are searched, and an arm's joints for a place of its hand; the answers are the same for any number.
pub(super) fn threads() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("LEGOPHYS_CONTACT_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// Report only (LEGOPHYS_DIAG_CONTACT_CHECK): every tenth tick each near pair is searched whole and from nothing, with all
/// corrections, and printed next to what the finder says: both deepest gaps, and for the worst touching point of the whole
/// search how far its direction is from any that was found.
fn check(geometry: &Geometry, poses: &[Isometry3<f64>], links: &Links, out: &[Touch]) {
    const NEAR: f32 = 0.3;
    let pieces = poses.len();
    let all: Vec<Isometry3<f64>> = poses.iter().chain(links.poses).copied().collect();
    let shape = |i: usize| if i < pieces { geometry.shape(i) } else { &links.shapes[i - pieces] };
    let boxes: Vec<Aabb> = all.iter().enumerate().map(|(i, p)| shape(i).compute_aabb(&p.cast()).loosened(0.5 * NEAR)).collect();
    // What a finder without any memory says: tells an answer kept for too long from one the search itself gets wrong.
    let mut fresh = Vec::new();
    Finder::new(0.1).find(geometry, poses, links, None, &mut fresh);
    for a in 0..pieces {
        for b in a + 1..all.len() {
            if !boxes[a].intersects(&boxes[b]) {
                continue;
            }
            let relative = all[a].inv_mul(&all[b]);
            let rel: Isometry3<f32> = relative.cast();
            let (first, second) = (geometry.shape(a), shape(b));
            let (na, nb) = (geometry.annuli(a), if b < pieces { geometry.annuli(b) } else { &crate::collision::SOLID });
            let mut manifolds: Vec<ContactManifold<(), V>> = Vec::new();
            crate::guarded::manifolds(&crate::hull_support::Dispatcher, &rel, first.as_ref(), second.as_ref(), NEAR, &mut manifolds, &mut None);
            drop_gjk_duplicates(&mut manifolds);
            tube::repair_invalid(first, second, &rel, &mut manifolds);
            crate::face_normal::correct_poly(first.as_ref(), second.as_ref(), &rel, NEAR, &mut manifolds);
            crate::face_clip::refine(first.as_ref(), second.as_ref(), &rel, NEAR, &mut manifolds, &[]);
            crate::seam::fix(first.as_ref(), second.as_ref(), &rel, &mut manifolds);
            crate::face_normal::correct(first.as_ref(), second.as_ref(), &rel, NEAR, &mut manifolds, &[],
                |s1, s2| na.get(&s1).is_some() || nb.get(&s2).is_some() || !na.end_clips(s1).is_empty() || !nb.end_clips(s2).is_empty());
            tube::refine(first, second, na, nb, &rel, NEAR, &mut manifolds);
            let theirs: Vec<(f64, V)> = manifolds.iter().flat_map(|m| {
                let normal = all[a].rotation * (m.subshape_pos1.unwrap_or_default().rotation * m.local_n1).cast::<f64>();
                m.points.iter().map(move |p| (f64::from(p.dist), normal))
            }).collect();
            let ours: Vec<(f64, V)> = out.iter().filter(|t| t.pair == [a as u32, b as u32]).flat_map(|t| t.points[..t.count as usize].iter().map(|p| (p.gap, t.normal))).collect();
            let deepest = |x: &[(f64, V)]| x.iter().map(|x| x.0).fold(9., f64::min);
            let (old, new) = (deepest(&theirs), deepest(&ours));
            let off = theirs.iter().filter(|x| x.0 < 0.02).map(|x| ours.iter().map(|y| y.1.dot(&x.1).clamp(-1., 1.).acos().to_degrees()).fold(180., f64::min)).fold(0., f64::max);
            if old < 0.1 || new < 0.1 {
                let again = fresh.iter().filter(|t| t.pair == [a as u32, b as u32]).flat_map(|t| t.points[..t.count as usize].iter().map(|p| p.gap)).fold(9., f64::min);
                eprintln!("CHECK {a} {b} {} {old:.4} {new:.4} {off:.1} {} {} {again:.4}", if b >= pieces { "arm" } else if a == 0 { "table" } else { "pieces" }, theirs.len(), ours.len());
            }
        }
    }
}
