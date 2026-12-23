//! Per-piece freezing (opt-in, LEGOPHYS_ACTIVE=1): pieces at rest are fixed supports until something would move them.
//!
//! A frozen piece has infinite mass and zero velocity for the tick and keeps its pose bit for bit. Pairs of two frozen
//! pieces (and frozen pieces on the table) are parked: no collision detection and no rows in the main solve; their
//! touching contact rows and impulses are kept.
//!
//! Freeze: slower than `still` mm/s at its surface for `ticks` ticks, moved less than `drift` mm over them, not touched
//! by the arm.
//!
//! Hold test, after every tick: a frozen piece whose loads changed (a moving neighbour presses, drags or leaves) is
//! solved alone against its parked contacts, with the usual contact law. If they can carry the new load it stays
//! frozen and passes the change on to the frozen pieces it rests against, which are tested in turn; if it would move
//! faster than `hold` times one tick of gravity it wakes. So loads spread through resting pieces without waking them,
//! and a piece whose support is taken away cannot stay in the air.
//!
//! When the tick would have pushed a frozen piece by more than `redo` ticks of gravity (an impact), the tick is redone
//! with that piece awake, at most `redos` times; otherwise it wakes for the next tick.
//!
//! Pieces an arm link can reach within the next ticks are always awake, and so are pieces given a velocity from
//! outside.
//!
//! Frozen pieces are listed only in the running world: a restored world starts with every piece awake and freezes
//! them again after `ticks` ticks.
use super::*;
use crate::{arm, Body, Contact, M, V};
use rapier3d::na::Isometry3;
use std::{cell::RefCell, collections::BTreeMap};

type Key = (usize, usize);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub on: bool,
    still: f64,
    ticks: u32,
    drift: f64,
    hold: f64,
    redo: f64,
    redos: usize,
    arm_margin: f64,
    rounds: u32,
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
            hold: get("LEGOPHYS_ACTIVE_HOLD", 0.02),
            redo: get("LEGOPHYS_ACTIVE_REDO", 0.25),
            redos: get("LEGOPHYS_ACTIVE_REDOS", 4.) as usize,
            arm_margin: get("LEGOPHYS_ACTIVE_ARM_MM", 1.),
            rounds: get("LEGOPHYS_ACTIVE_ROUNDS", 50.) as u32,
        }
    })
}

thread_local! {
    static FROZEN: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
    /// Contact rows of the last tick with their solved impulses, by pair.
    static SOLVED: RefCell<BTreeMap<Key, Vec<Contact>>> = const { RefCell::new(BTreeMap::new()) };
}

/// Pieces held fixed for the tick being advanced; empty when freezing is off.
pub(crate) fn mask() -> Vec<bool> {
    FROZEN.with(|f| f.borrow().clone())
}

/// Keep this tick's rows and solved impulses. The pair cache is no substitute: for sticking groups it holds the
/// iterative solver's own warm start, which can be far from balance.
pub(crate) fn record(contacts: &[Contact]) {
    if FROZEN.with(|f| f.borrow().is_empty()) {
        return;
    }
    SOLVED.with(|s| {
        let mut s = s.borrow_mut();
        s.clear();
        for c in contacts {
            if c.bias == 0. || c.impulse != V::zeros() {
                s.entry((c.pair[0], c.pair[1])).or_default().push(c.clone());
            }
        }
    });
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

struct Parked {
    pair: Pair,
    rows: Vec<Contact>,
}

#[derive(Default, Clone)]
pub(crate) struct Stats {
    pub ticks: u64,
    pub redone: u64,
    pub tests: u64,
    pub active_sum: u64,
    pub active_max: usize,
    pub active_now: usize,
    pub woken: [u64; 3],
    pub frozen: u64,
}

#[derive(Default)]
pub(crate) struct ActiveSet {
    frozen: Vec<bool>,
    quiet: Vec<u32>,
    anchor: Vec<Isometry3<f64>>,
    parked: BTreeMap<Key, Parked>,
    /// Solved rows of the pairs in the live cache.
    live: BTreeMap<Key, Vec<Contact>>,
    /// Parked pairs of each piece.
    links_of: Vec<Vec<Key>>,
    /// Velocity and spin per tick that keep a frozen piece in balance beyond its recorded contact impulses, taken when
    /// it froze: it was at rest then, so what the rows leave open (rolling resistance, solver remainder) was carried.
    base: Vec<(V, V)>,
    /// Circumscribed radius about the centre of mass, mm.
    radius: Vec<f64>,
    /// Arm proximity: (link, piece) -> link travel below which the link cannot reach the frozen piece.
    clear: BTreeMap<(usize, usize), f64>,
    travel: [f64; 6],
    links: Option<[Isometry3<f64>; 6]>,
    pub stats: Stats,
}

const LOAD: usize = 0;
const ARM: usize = 1;
const OUTSIDE: usize = 2;

impl ActiveSet {
    pub fn frozen(&self) -> Vec<bool> {
        self.frozen.iter().skip(1).copied().collect()
    }

    /// Take over the world's pairs at the start of a `World.step` call.
    pub fn enter(&mut self, geometry: &Geometry, poses: &[Isometry3<f64>], bodies: &[Body], cache: &mut BTreeMap<Key, Pair>) {
        let n = poses.len();
        let known = self.frozen.len();
        for i in known..n {
            let bounds = geometry.shape(i).compute_local_aabb();
            let radius = bounds.half_extents().norm() + (bounds.center().cast::<f64>() - geometry.center(i)).norm() as f32;
            self.radius.push(f64::from(radius));
            self.frozen.push(i == 0);
            self.quiet.push(0);
            self.anchor.push(poses[i]);
            self.base.push((V::zeros(), V::zeros()));
        }
        let still = |i: usize| bodies[i].velocity == V::zeros() && bodies[i].spin == V::zeros();
        for i in 1..n {
            if self.frozen[i] && !still(i) {
                self.frozen[i] = false;
                self.quiet[i] = 0;
                self.stats.woken[OUTSIDE] += 1;
            }
        }
        self.park(cache);
    }

    /// Give the parked pairs back so the world's pair cache is complete between calls.
    pub fn leave(&mut self, cache: &mut BTreeMap<Key, Pair>) {
        for (key, p) in std::mem::take(&mut self.parked) {
            cache.insert(key, p.pair);
            self.live.insert(key, p.rows);
        }
    }

    /// Move pairs of two frozen pieces out of the live cache.
    fn park(&mut self, cache: &mut BTreeMap<Key, Pair>) {
        let keys: Vec<_> = cache.keys().filter(|&&(a, b)| self.frozen[a] && self.frozen[b]).copied().collect();
        for key in keys {
            let pair = cache.remove(&key).unwrap();
            let rows = self.live.remove(&key).unwrap_or_default();
            self.parked.insert(key, Parked { pair, rows });
        }
        self.index();
    }

    fn index(&mut self) {
        self.links_of.iter_mut().for_each(Vec::clear);
        self.links_of.resize(self.frozen.len(), Vec::new());
        for &(a, b) in self.parked.keys() {
            self.links_of[a].push((a, b));
            self.links_of[b].push((a, b));
        }
    }

    fn wake(&mut self, wake: &[(usize, usize)], cache: &mut BTreeMap<Key, Pair>) {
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
                self.live.insert(key, p.rows);
            }
            self.index();
        }
    }

    /// Impulses of moving neighbours on every frozen piece: force and moment about its centre of mass.
    fn outside(&self) -> Vec<(V, V)> {
        let mut outside = vec![(V::zeros(), V::zeros()); self.frozen.len()];
        for (&(a, b), rows) in &self.live {
            for c in rows {
                if self.frozen[a] && a > 0 {
                    outside[a].0 -= c.impulse;
                    outside[a].1 -= c.arms[0].cross(&c.impulse);
                }
                if self.frozen[b] {
                    outside[b].0 += c.impulse;
                    outside[b].1 += c.arms[1].cross(&c.impulse);
                }
            }
        }
        outside
    }

    /// Frozen piece `i` with the velocity one tick of its loads and gravity would give it.
    fn loaded(&self, i: usize, (force, moment): (V, V), geometry: &Geometry, poses: &[Isometry3<f64>], bodies: &[Body], gravity_step: f64) -> Body {
        let rot = poses[i].rotation.to_rotation_matrix();
        let inverse_inertia = rot * geometry.inertia(i) * rot.inverse();
        let inverse_mass = bodies[i].inverse_mass;
        let mut body = Body {
            velocity: force * inverse_mass - V::z() * gravity_step + self.base[i].0,
            spin: inverse_inertia * moment + self.base[i].1,
            inverse_mass,
            inverse_inertia,
        };
        for &key in &self.links_of[i] {
            let (side, sign) = if key.0 == i { (0, -1.) } else { (1, 1.) };
            for c in &self.parked[&key].rows {
                body.apply(c.arms[side], c.impulse * sign);
            }
        }
        body
    }

    /// Hold test: spread changed loads through the frozen pieces. Returns the pieces that would move and the speed
    /// (mm/s at the surface) they would reach in this tick.
    fn relax(&mut self, geometry: &Geometry, poses: &[Isometry3<f64>], bodies: &[Body], gravity_step: f64) -> Vec<(usize, f64)> {
        let limit = config().hold * gravity_step;
        let n = self.frozen.len();
        let outside = self.outside();
        let mut queue: std::collections::VecDeque<usize> = (1..n).filter(|&i| self.frozen[i]).collect();
        let rounds = config().rounds;
        let mut tested = vec![0u32; n];
        let mut moving = vec![false; n];
        let mut out = Vec::new();
        while let Some(i) = queue.pop_front() {
            let mut body = self.loaded(i, outside[i], geometry, poses, bodies, gravity_step);
            let force = outside[i].0;
            let speed = |b: &Body| b.velocity.norm() + b.spin.norm() * self.radius[i];
            if speed(&body) <= limit {
                continue;
            }
            tested[i] += 1;
            self.stats.tests += 1;
            let before = speed(&body);
            let log = crate::env_flag!("LEGOPHYS_ACTIVE_LOG");
            // Alone against its parked contacts, whose other sides are fixed.
            let mut changed = Vec::new();
            for sweep in 0..200 {
                let mut largest = 0f64;
                for &key in &self.links_of[i] {
                    let (side, sign) = if key.0 == i { (0, -1.) } else { (1, 1.) };
                    let rows = &mut self.parked.get_mut(&key).unwrap().rows;
                    for c in rows.iter_mut() {
                        let normal = c.normal * sign;
                        let response = body.response(c.arms[side]);
                        let old = c.impulse * sign;
                        let v = body.speed(c.arms[side]);
                        let load = (old.dot(&normal) - (normal.dot(&v) + c.bias) / normal.dot(&(response * normal))).max(0.);
                        let next = if c.bias > 0. {
                            normal * load
                        } else {
                            let slip = v + response * normal * (load - old.dot(&normal));
                            let across = |x: V| x - normal * normal.dot(&x);
                            let free = across(old) - across(slip) / (response.trace() - normal.dot(&(response * normal))).max(1e-12);
                            normal * load + free.cap_magnitude(c.friction * load)
                        };
                        let delta = next - old;
                        body.apply(c.arms[side], delta);
                        c.impulse = next * sign;
                        largest = largest.max(delta.norm() * body.inverse_mass);
                    }
                    if sweep == 0 {
                        changed.push(if key.0 == i { key.1 } else { key.0 });
                    }
                }
                if largest < 0.02 * limit || (sweep % 8 == 7 && speed(&body) < 0.5 * limit) {
                    break;
                }
            }
            if log {
                let rows: Vec<_> = self.links_of[i].iter().map(|k| (*k, self.parked[k].rows.iter().map(|c| (c.bias, c.normal.dot(&c.impulse) * body.inverse_mass / gravity_step)).collect::<Vec<_>>())).collect();
                eprintln!("HOLD tick {} piece {i} speed {before:.3} -> {:.3} limit {limit:.3} outside {:.2} rows {}", self.stats.ticks, speed(&body),
                    force.norm() * body.inverse_mass / gravity_step,
                    rows.iter().map(|(k, r)| format!("{k:?}:{}", r.iter().map(|x| format!("{:.2}{}", x.1, if x.0 > 0. { "s" } else { "" })).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(" "));
            }
            // Loads that keep going back and forth mean the group cannot hold together, whatever each piece could do
            // alone: wake it.
            if speed(&body) > limit || tested[i] >= rounds {
                if !moving[i] {
                    moving[i] = true;
                    out.push((i, speed(&body)));
                }
                continue;
            }
            for j in changed {
                if j > 0 && !moving[j] && !queue.contains(&j) {
                    queue.push_back(j);
                }
            }
        }
        out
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
        cache: &mut BTreeMap<Key, Pair>,
        dt: f64,
        gravity: V,
        mut robot: Option<(&mut arm::coupled::Robot, f64)>,
    ) -> f32 {
        let c = config();
        let gravity_step = -gravity.z * dt;
        let mut wake = Vec::new();
        if let Some((r, _)) = &robot {
            self.arm_reach(geometry, poses, r, &mut wake);
        }
        self.wake(&wake, cache);
        let mut redo = 0;
        let depth = loop {
            let start = (redo < c.redos).then(|| {
                (poses.to_vec(), bodies.iter().map(|b| (b.velocity, b.spin)).collect::<Vec<_>>(), cache.clone(), robot.as_ref().map(|(r, _)| (**r).clone()))
            });
            let mark = crate::impulse_ledger::mark();
            let depth = self.tick(geometry, poses, bodies, cache, dt, gravity, robot.as_mut().map(|(r, t)| (&mut **r, *t)));
            // Loads on the frozen pieces are those of the start-of-tick geometry; frozen poses did not change.
            let moved = self.relax(geometry, poses, bodies, gravity_step);
            let hit: Vec<_> = moved.iter().filter(|m| m.1 > c.redo * gravity_step).map(|m| (m.0, LOAD)).collect();
            let Some((poses0, bodies0, cache0, robot0)) = start.filter(|_| !hit.is_empty()) else {
                self.wake(&moved.iter().map(|m| (m.0, LOAD)).collect::<Vec<_>>(), cache);
                break depth;
            };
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
        self.settle(geometry, poses, bodies, cache, gravity_step, robot.as_ref().map(|(r, _)| &**r));
        depth
    }

    fn tick(
        &mut self,
        geometry: &Geometry,
        poses: &mut [Isometry3<f64>],
        bodies: &mut [Body],
        cache: &mut BTreeMap<Key, Pair>,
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
        cache: &mut BTreeMap<Key, Pair>,
        gravity_step: f64,
        robot: Option<&arm::coupled::Robot>,
    ) {
        let c = config();
        let n = poses.len();
        let mut touched = vec![false; n];
        if let Some(r) = robot {
            r.mark_dynamic_contacts(&mut touched);
        }
        let mut supported = vec![false; n];
        for (&(a, b), rows) in &self.live {
            if rows.iter().any(|r| r.impulse != V::zeros()) {
                supported[a] = true;
                supported[b] = true;
            }
        }
        let (mut active, mut fresh) = (0, Vec::new());
        for i in 1..n {
            if self.frozen[i] {
                continue;
            }
            active += 1;
            let speed = bodies[i].velocity.norm() + bodies[i].spin.norm() * self.radius[i];
            if touched[i] || !supported[i] || speed > c.still {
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
            if moved.translation.vector.norm() + moved.rotation.angle() * self.radius[i] > c.drift {
                self.quiet[i] = 0;
                continue;
            }
            self.frozen[i] = true;
            self.stats.frozen += 1;
            bodies[i].velocity = V::zeros();
            bodies[i].spin = V::zeros();
            self.clear.retain(|k, _| k.1 != i);
            fresh.push(i);
        }
        self.stats.ticks += 1;
        self.stats.active_sum += active as u64;
        self.stats.active_max = self.stats.active_max.max(active);
        self.stats.active_now = self.frozen.iter().filter(|f| !**f).count();
        if !fresh.is_empty() {
            self.park(cache);
            let outside = self.outside();
            for &i in &fresh {
                self.base[i] = (V::zeros(), V::zeros());
                let left = self.loaded(i, outside[i], geometry, poses, bodies, gravity_step);
                self.base[i] = (-left.velocity, -left.spin);
            }
        }
    }
}
