//! Per-piece freezing (opt-in, LEGOPHYS_ACTIVE=1): pieces at rest are fixed supports until something disturbs them.
//!
//! A frozen piece has infinite mass and zero velocity for the tick and keeps its pose bit for bit; pairs of two frozen
//! pieces (and frozen pieces on the table) are parked: no collision detection, no solver rows, contact impulses kept.
//!
//! Freeze: slower than `still` mm/s at its surface for `ticks` ticks, moved less than `drift` mm over them, not touched
//! by the arm, and the contact impulses balance its weight to within `balance` / 2.
//!
//! Wake, checked before every tick:
//! - load: the contact impulses on it (parked ones plus last tick's from moving neighbours) no longer balance its
//!   weight to within `balance` of that weight (force, or moment at the piece's smallest half extent). This is how a
//!   disturbance spreads outward: a woken piece passes its changed loads on to the frozen pieces it touches.
//! - approach: a neighbour faster than `fast` mm/s can reach it this tick (else it would act as a wall for one tick);
//! - arm: an arm link can reach it within the next ticks;
//! - it was given a velocity from outside.
//!
//! A tick whose solve loads a frozen piece with more than `redo` times its weight (an impact the approach test could
//! not foresee, e.g. through a third piece) is redone with that piece awake, at most `redos` times.
//!
//! State is derived, not stored in snapshots: frozen pieces have exactly zero velocity and their pairs are in the
//! world's pair cache between `World.step` calls, so a restored world finds its frozen pieces again.
use super::*;
use crate::{arm, Body, M, V};
use rapier3d::na::{Isometry3, Point3};
use std::{cell::RefCell, collections::BTreeMap};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub on: bool,
    still: f64,
    ticks: u32,
    drift: f64,
    balance: f64,
    fast: f64,
    redo: f64,
    redos: usize,
    arm_margin: f64,
}

pub(crate) fn config() -> &'static Config {
    static C: std::sync::OnceLock<Config> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let get = |name: &str, default: f64| std::env::var(name).ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(default);
        Config {
            on: crate::env_on("LEGOPHYS_ACTIVE"),
            still: get("LEGOPHYS_ACTIVE_STILL_MM_S", 0.5),
            ticks: get("LEGOPHYS_ACTIVE_TICKS", 10.) as u32,
            drift: get("LEGOPHYS_ACTIVE_DRIFT_MM", 0.005),
            balance: get("LEGOPHYS_ACTIVE_BALANCE", 0.1),
            fast: get("LEGOPHYS_ACTIVE_FAST_MM_S", 10.),
            redo: get("LEGOPHYS_ACTIVE_REDO", 3.),
            redos: get("LEGOPHYS_ACTIVE_REDOS", 3.) as usize,
            arm_margin: get("LEGOPHYS_ACTIVE_ARM_MM", 1.),
        }
    })
}

thread_local! {
    static FROZEN: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
    /// Solved load of every pair of the last tick.
    static SOLVED: RefCell<BTreeMap<(usize, usize), Load>> = const { RefCell::new(BTreeMap::new()) };
}

/// Keep the solved impulses of this tick. The pair cache is no substitute: for sticking groups it holds the iterative
/// solver's own warm start, which can be far from balance.
pub(crate) fn record(contacts: &[crate::Contact]) {
    if FROZEN.with(|f| f.borrow().is_empty()) {
        return;
    }
    SOLVED.with(|s| {
        let mut s = s.borrow_mut();
        s.clear();
        for c in contacts {
            let l = s.entry((c.pair[0], c.pair[1])).or_insert(Load::ZERO);
            l.force += c.impulse;
            l.moment_a -= c.arms[0].cross(&c.impulse);
            l.moment_b += c.arms[1].cross(&c.impulse);
        }
    });
}

/// Pieces held fixed for the tick being advanced; empty when freezing is off.
pub(crate) fn mask() -> Vec<bool> {
    FROZEN.with(|f| f.borrow().clone())
}

/// Sets the mask for one tick and clears it even if the tick panics.
struct MaskGuard;
impl MaskGuard {
    fn set(mask: &[bool]) -> Self {
        FROZEN.with(|f| {
            let mut f = f.borrow_mut();
            f.clear();
            f.extend_from_slice(mask);
        });
        Self
    }
}
impl Drop for MaskGuard {
    fn drop(&mut self) {
        FROZEN.with(|f| f.borrow_mut().clear());
    }
}

/// Impulse (mass-normalised, per tick) a pair puts on its bodies: force on b (a gets the opposite), moments about each
/// centre of mass.
#[derive(Clone, Copy)]
struct Load {
    force: V,
    moment_a: V,
    moment_b: V,
}
impl Load {
    const ZERO: Load = Load { force: V::new(0., 0., 0.), moment_a: V::new(0., 0., 0.), moment_b: V::new(0., 0., 0.) };
}

/// Load from the cached (warm-start) impulses: only for restored worlds, which have no solved loads yet.
fn cached_load(geometry: &Geometry, poses: &[Isometry3<f64>], (a, b): (usize, usize), pair: &Pair) -> Load {
    let mut out = Load::ZERO;
    let (ca, cb) = (poses[a] * geometry.center(a), poses[b] * geometry.center(b));
    let mut add = |local: Point3<f32>, impulse: V| {
        if impulse != V::zeros() {
            let point = poses[a] * local.cast::<f64>();
            out.force += impulse;
            out.moment_a -= (point - ca).cross(&impulse);
            out.moment_b += (point - cb).cross(&impulse);
        }
    };
    for m in &pair.manifolds {
        let place = m.subshape_pos1.unwrap_or_default();
        for p in &m.points {
            add(place * p.local_p1, p.data);
        }
    }
    for w in &pair.curved_warm {
        add(w.2, w.3);
    }
    out
}

struct Parked {
    pair: Pair,
    load: Load,
}

#[derive(Default, Clone)]
pub(crate) struct Stats {
    pub ticks: u64,
    pub redone: u64,
    pub active_sum: u64,
    pub active_max: usize,
    pub active_now: usize,
    pub woken: [u64; 4],
    pub frozen: u64,
}

#[derive(Default)]
pub(crate) struct ActiveSet {
    frozen: Vec<bool>,
    quiet: Vec<u32>,
    anchor: Vec<Isometry3<f64>>,
    parked: BTreeMap<(usize, usize), Parked>,
    /// Sum of the parked loads on each piece: force, moment about its centre of mass.
    held: Vec<(V, V)>,
    /// Smallest half extent and circumscribed radius about the centre of mass, mm.
    size: Vec<(f64, f64)>,
    /// Arm proximity: (link, piece) -> link travel below which the link cannot reach the frozen piece.
    clear: BTreeMap<(usize, usize), f64>,
    travel: [f64; 6],
    links: Option<[Isometry3<f64>; 6]>,
    pub stats: Stats,
    /// Solved loads of the pairs in the live cache.
    live: BTreeMap<(usize, usize), Load>,
}

const LOAD: usize = 0;
const APPROACH: usize = 1;
const ARM: usize = 2;
const OUTSIDE: usize = 3;

impl ActiveSet {
    pub fn frozen(&self) -> Vec<bool> {
        self.frozen.iter().skip(1).copied().collect()
    }

    /// Take over the world's pairs at the start of a `World.step` call.
    pub fn enter(&mut self, geometry: &Geometry, poses: &[Isometry3<f64>], bodies: &[Body], cache: &mut BTreeMap<(usize, usize), Pair>, weight: f64) {
        let n = poses.len();
        let known = self.frozen.len();
        for i in known..n {
            let bounds = geometry.shape(i).compute_local_aabb();
            let half = bounds.half_extents();
            let radius = half.norm() + (bounds.center().cast::<f64>() - geometry.center(i)).norm() as f32;
            self.size.push((f64::from(half.min()), f64::from(radius)));
            self.frozen.push(i == 0);
            self.quiet.push(0);
            self.anchor.push(poses[i]);
            self.held.push((V::zeros(), V::zeros()));
        }
        if known == 0 && n > 1 {
            // A restored world: exactly motionless pieces whose saved contacts carry their weight were frozen.
            let mut sums = vec![(V::zeros(), V::zeros()); n];
            for (&key, pair) in cache.iter() {
                let l = cached_load(geometry, poses, key, pair);
                add(&mut sums, key, &l);
                self.live.insert(key, l);
            }
            for i in 1..n {
                let still = bodies[i].velocity == V::zeros() && bodies[i].spin == V::zeros();
                self.frozen[i] = still && self.imbalance(i, sums[i], bodies[i].inverse_mass, weight) <= config().balance;
            }
        } else {
            for i in 1..n {
                if self.frozen[i] && (bodies[i].velocity != V::zeros() || bodies[i].spin != V::zeros()) {
                    self.frozen[i] = false;
                    self.quiet[i] = 0;
                    self.stats.woken[OUTSIDE] += 1;
                }
            }
        }
        self.park(cache);
    }

    /// Give the parked pairs back so the world's pair cache is complete between calls.
    pub fn leave(&mut self, cache: &mut BTreeMap<(usize, usize), Pair>) {
        for (key, p) in std::mem::take(&mut self.parked) {
            cache.insert(key, p.pair);
            self.live.insert(key, p.load);
        }
    }

    /// Move pairs of two frozen pieces out of the live cache.
    fn park(&mut self, cache: &mut BTreeMap<(usize, usize), Pair>) {
        let keys: Vec<_> = cache.keys().filter(|&&(a, b)| self.frozen[a] && self.frozen[b]).copied().collect();
        for key in keys {
            let pair = cache.remove(&key).unwrap();
            let load = self.live.remove(&key).unwrap_or(Load::ZERO);
            self.parked.insert(key, Parked { pair, load });
        }
        self.sum();
    }

    fn sum(&mut self) {
        self.held.iter_mut().for_each(|h| *h = (V::zeros(), V::zeros()));
        for (&key, p) in &self.parked {
            add(&mut self.held, key, &p.load);
        }
    }

    /// Unbalanced part of the impulses on a resting piece, relative to its weight.
    fn imbalance(&self, i: usize, (force, moment): (V, V), inverse_mass: f64, weight: f64) -> f64 {
        let full = weight / inverse_mass;
        let force = (force - V::z() * full).norm() / full;
        force.max(moment.norm() / (full * self.size[i].0))
    }

    fn wake(&mut self, wake: &[(usize, usize)], cache: &mut BTreeMap<(usize, usize), Pair>) {
        let mut any = false;
        for &(i, why) in wake {
            if i > 0 && self.frozen[i] {
                self.frozen[i] = false;
                self.quiet[i] = 0;
                self.stats.woken[why] += 1;
                any = true;
            }
        }
        if any {
            let keys: Vec<_> = self.parked.keys().filter(|&&(a, b)| !(self.frozen[a] && self.frozen[b])).copied().collect();
            for key in keys {
                let p = self.parked.remove(&key).unwrap();
                cache.insert(key, p.pair);
                self.live.insert(key, p.load);
            }
            self.sum();
        }
    }

    /// Total impulse on every piece, complete for frozen ones.
    fn loads(&self) -> Vec<(V, V)> {
        let mut sums = self.held.clone();
        for (&key, l) in &self.live {
            add(&mut sums, key, l);
        }
        sums
    }

    fn arm_reach(&mut self, geometry: &Geometry, poses: &[Isometry3<f64>], robot: &arm::coupled::Robot, wake: &mut Vec<(usize, usize)>) {
        let frames = robot.frames();
        let last = self.links.replace(frames);
        for link in 0..6 {
            let shape = robot.link_shape(link);
            let step = last.map_or(0., |last| {
                let moved = last[link].inv_mul(&frames[link]);
                let bounds = shape.compute_local_aabb();
                let radius = f64::from(bounds.mins.coords.abs().sup(&bounds.maxs.coords.abs()).norm());
                moved.translation.vector.norm() + radius * moved.rotation.angle()
            });
            self.travel[link] += step;
            // The next tick can be faster than the last one.
            let margin = config().arm_margin + 2. * step;
            let bounds = shape.compute_aabb(&frames[link].cast());
            for i in 1..poses.len() {
                if !self.frozen[i] || self.clear.get(&(link, i)).is_some_and(|&limit| self.travel[link] + margin < limit) {
                    continue;
                }
                let other = geometry.shape(i).compute_aabb(&poses[i].cast());
                let gap = f64::from((bounds.mins - other.maxs).sup(&(other.mins - bounds.maxs)).map(|x| x.max(0.)).norm());
                let gap = if gap > margin {
                    gap
                } else {
                    let (f, p) = (frames[link].cast::<f32>(), poses[i].cast::<f32>());
                    rapier3d::parry::query::distance(&f, shape.as_ref(), &p, geometry.shape(i).as_ref()).map_or(0., f64::from)
                };
                if gap <= margin {
                    self.clear.remove(&(link, i));
                    wake.push((i, ARM));
                } else {
                    self.clear.insert((link, i), self.travel[link] + gap);
                }
            }
        }
    }

    /// One tick with resting pieces frozen.
    pub fn advance(
        &mut self,
        geometry: &Geometry,
        poses: &mut [Isometry3<f64>],
        bodies: &mut [Body],
        cache: &mut BTreeMap<(usize, usize), Pair>,
        dt: f64,
        gravity: V,
        mut robot: Option<(&mut arm::coupled::Robot, f64)>,
    ) -> f32 {
        let c = config();
        let weight = -gravity.z * dt;
        let mut wake = Vec::new();
        if let Some((r, _)) = &robot {
            self.arm_reach(geometry, poses, r, &mut wake);
        }
        let loads = self.loads();
        for (&(a, b), pair) in cache.iter() {
            if a == 0 || self.frozen[a] == self.frozen[b] {
                continue;
            }
            let (moving, still) = if self.frozen[a] { (b, a) } else { (a, b) };
            let speed = bodies[moving].velocity.norm() + bodies[moving].spin.norm() * self.size[moving].1;
            if speed > c.fast && pair.manifolds.iter().any(|m| m.points.iter().any(|p| f64::from(p.dist) < 0.02 + speed * dt)) {
                wake.push((still, APPROACH));
            }
        }
        for i in 1..poses.len() {
            if self.frozen[i] && self.imbalance(i, loads[i], bodies[i].inverse_mass, weight) > c.balance {
                wake.push((i, LOAD));
            }
        }
        self.wake(&wake, cache);
        let mut redo = 0;
        let depth = loop {
            let start = (redo < c.redos).then(|| {
                (poses.to_vec(), bodies.iter().map(|b| (b.velocity, b.spin)).collect::<Vec<_>>(), cache.clone(), robot.as_ref().map(|(r, _)| (**r).clone()))
            });
            let mark = crate::impulse_ledger::mark();
            let depth = self.tick(geometry, poses, bodies, cache, dt, gravity, robot.as_mut().map(|(r, t)| (&mut **r, *t)));
            let Some((poses0, bodies0, cache0, robot0)) = start else { break depth };
            let loads = self.loads();
            let hit: Vec<_> = (1..poses.len())
                .filter(|&i| self.frozen[i] && self.imbalance(i, loads[i], bodies[i].inverse_mass, weight) > c.redo)
                .map(|i| (i, LOAD))
                .collect();
            if hit.is_empty() {
                break depth;
            }
            poses.copy_from_slice(&poses0);
            for (b, (v, w)) in bodies.iter_mut().zip(bodies0) {
                b.velocity = v;
                b.spin = w;
            }
            *cache = cache0;
            if let (Some((r, _)), Some(r0)) = (robot.as_mut(), robot0) {
                **r = r0;
            }
            crate::impulse_ledger::rewind(&mark);
            self.wake(&hit, cache);
            self.stats.redone += 1;
            redo += 1;
        };
        self.settle(geometry, poses, bodies, cache, weight, robot.as_ref().map(|(r, _)| &**r));
        depth
    }

    fn tick(
        &mut self,
        geometry: &Geometry,
        poses: &mut [Isometry3<f64>],
        bodies: &mut [Body],
        cache: &mut BTreeMap<(usize, usize), Pair>,
        dt: f64,
        gravity: V,
        robot: Option<(&mut arm::coupled::Robot, f64)>,
    ) -> f32 {
        let masses: Vec<f64> = bodies.iter().map(|b| b.inverse_mass).collect();
        for (i, b) in bodies.iter_mut().enumerate().skip(1) {
            if self.frozen[i] {
                *b = Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() };
            }
        }
        let guard = MaskGuard::set(&self.frozen);
        let depth = advance_scene_cc1(geometry, poses, bodies, cache, dt, gravity, robot);
        drop(guard);
        self.live = SOLVED.with(|s| std::mem::take(&mut *s.borrow_mut()));
        for (i, b) in bodies.iter_mut().enumerate().skip(1) {
            if self.frozen[i] {
                b.velocity = V::zeros();
                b.spin = V::zeros();
                b.inverse_mass = masses[i];
            }
        }
        depth
    }

    /// Freeze the pieces that have come to rest.
    fn settle(
        &mut self,
        geometry: &Geometry,
        poses: &[Isometry3<f64>],
        bodies: &mut [Body],
        cache: &mut BTreeMap<(usize, usize), Pair>,
        weight: f64,
        robot: Option<&arm::coupled::Robot>,
    ) {
        let c = config();
        let n = poses.len();
        let mut touched = vec![false; n];
        if let Some(r) = robot {
            r.mark_dynamic_contacts(&mut touched);
        }
        let mut ready = Vec::new();
        let mut active = 0;
        for i in 1..n {
            if self.frozen[i] {
                continue;
            }
            active += 1;
            let speed = bodies[i].velocity.norm() + bodies[i].spin.norm() * self.size[i].1;
            if touched[i] || speed > c.still {
                self.quiet[i] = 0;
                continue;
            }
            if self.quiet[i] == 0 {
                self.anchor[i] = poses[i];
            }
            self.quiet[i] += 1;
            if self.quiet[i] < c.ticks {
                continue;
            }
            let moved = self.anchor[i].inv_mul(&poses[i]);
            if moved.translation.vector.norm() + moved.rotation.angle() * self.size[i].1 > c.drift {
                self.quiet[i] = 0;
                continue;
            }
            ready.push(i);
        }
        self.stats.ticks += 1;
        self.stats.active_sum += active as u64;
        self.stats.active_max = self.stats.active_max.max(active);
        if !ready.is_empty() {
            let sums = self.loads();
            for i in ready {
                if self.imbalance(i, sums[i], bodies[i].inverse_mass, weight) > 0.5 * c.balance {
                    continue;
                }
                self.frozen[i] = true;
                self.stats.frozen += 1;
                bodies[i].velocity = V::zeros();
                bodies[i].spin = V::zeros();
                active -= 1;
                self.clear.retain(|k, _| k.1 != i);
            }
            self.park(cache);
        }
        self.stats.active_now = active;
    }
}

fn add(sums: &mut [(V, V)], (a, b): (usize, usize), l: &Load) {
    sums[b].0 += l.force;
    sums[b].1 += l.moment_b;
    sums[a].0 -= l.force;
    sums[a].1 += l.moment_a;
}
