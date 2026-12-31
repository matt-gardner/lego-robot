//! The real-time step: one implicit step per tick for the pile and the arm together, from one contact search
//! (fast_contacts.rs) and one solve with slightly soft contacts (src/soft.rs, src/cone.rs).
use super::*;
use crate::fast_touch::Touch;
use crate::sparse::{Six, Symbolic, FIXED};
use crate::soft::{Law, Pair as Couple, Path, Problem, Spot};
use std::cell::RefCell;
use std::collections::HashMap;

struct Settings {
    /// Stiffness of a contact point, N/m.
    stiffness: f64,
    ease: f64,
    hair: f64,
    keep: f64,
    /// Damping of the arm's contacts with pieces, N s/m, and of those with nothing light between: with the table and
    /// with itself.
    damp: f64,
    firm_damp: f64,
    /// How many times stiffer than between pieces contacts are where no light piece takes part: arm and table, arm and
    /// itself. There the motors press with all their force.
    firm: f64,
    /// The same between arm and piece, where the hand squeezes with some 20 N.
    grip: f64,
    /// How far (mm) from a point the gripper and the jaw hold a piece against twisting and rolling (`Spot::reach`).
    reach: [f64; 2],
    /// Whether pieces resist rolling, each as its material says.
    rolling: bool,
    /// Ticks per line of the log; 0: none.
    log: usize,
    /// Print the contacts of this body in every tick; 0: of none.
    watch: usize,
    dump: Option<String>,
    /// Write only problems whose last step still changed a speed by more than this, mm/s; 0: every 25th.
    trouble: f64,
    /// Pieces at rest that nothing comes near are left out.
    sleep: bool,
    /// Change of speed (mm/s) in the last tick from which on the solver starts as far out as it can; 0: always.
    calm: f64,
    path: Path,
}

fn settings() -> &'static Settings {
    static S: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    let setting = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    S.get_or_init(|| Settings {
        stiffness: setting("LEGOPHYS_SOFT_K", 3e4),
        ease: setting("LEGOPHYS_SOFT_EASE", 0.02),
        hair: setting("LEGOPHYS_SOFT_HAIR", 0.01),
        keep: setting("LEGOPHYS_SOFT_KEEP", 1.),
        // As much more than between bare springs as `grip` is stiffer: a contact also builds up load until its overlap is
        // gone, and with less damping that keeps the heavy geared jaw swinging against a piece it squeezes.
        damp: setting("LEGOPHYS_SOFT_DAMP", 3000.),
        firm_damp: setting("LEGOPHYS_SOFT_FIRM_DAMP", 3000.),
        firm: setting("LEGOPHYS_SOFT_FIRM", 10.),
        grip: setting("LEGOPHYS_SOFT_GRIP", 10.),
        // The robot's model: MuJoCo's condim 6, 5 mm against twisting. Rolling stays free: all three draw on one friction,
        // and a reach as short as that between pieces (0.01 mm) lets the least rolling use it up, so that a grip slips.
        reach: [setting("LEGOPHYS_SOFT_TWIST", 5.), setting("LEGOPHYS_SOFT_ROLL", 0.)],
        rolling: setting("LEGOPHYS_SOFT_ROLLING", 1.) > 0.,
        log: setting("LEGOPHYS_SOFT_LOG", 0.) as usize,
        watch: setting("LEGOPHYS_SOFT_WATCH", 0.) as usize,
        dump: std::env::var("LEGOPHYS_SOFT_DUMP").ok(),
        trouble: setting("LEGOPHYS_SOFT_TROUBLE", 0.),
        sleep: setting("LEGOPHYS_SOFT_SLEEP", 1.) > 0.,
        calm: setting("LEGOPHYS_SOFT_CALM", 20.),
        path: Path {
            begin: setting("LEGOPHYS_CONE_BEGIN", 10.),
            near: 0.,
            least: setting("LEGOPHYS_CONE_LEAST", 0.003),
            shrink: setting("LEGOPHYS_CONE_SHRINK", 0.1),
            // Smaller parts settle some jams sooner, but then the slip lags behind and a tile pressed at its rim tips
            // over (bench/turning.py).
            share: setting("LEGOPHYS_CONE_SHARE", 0.5),
            hold: setting("LEGOPHYS_CONE_HOLD", 0.05),
            steps: setting("LEGOPHYS_SOFT_STEPS", 12.) as usize,
            settled: setting("LEGOPHYS_SOFT_SETTLED", 0.2),
            sure: true,
            loose: setting("LEGOPHYS_CONE_LOOSE", 30.),
            missed: setting("LEGOPHYS_CONE_MISSED", 5.),
            // In newtons here.
            neat: setting("LEGOPHYS_CONE_NEAT", 0.002),
            rounds: setting("LEGOPHYS_CONE_ROUNDS", 4.) as usize,
            agreed: setting("LEGOPHYS_CONE_AGREED", 3.),
        },
    })
}

#[derive(Default)]
pub(crate) struct Memory {
    finder: Option<fast_contacts::Finder>,
    touches: Vec<Touch>,
    /// Last impulse on the second body, by pair and point.
    impulses: HashMap<([u32; 2], u32), Carried>,
    /// Largest change of a contact's speed in the last tick, mm/s.
    changed: f64,
    /// What each joint's dry friction gave in the last tick: all it can while the joint moves, else the joint is held.
    pull: [f64; 6],
    rest: Vec<Rest>,
    /// What touched in the last tick, for those who ask; not saved.
    pub held: Vec<Held>,
    /// How many pieces slept in the last tick.
    pub asleep: usize,
}

/// A point at which two bodies touched in the last tick, and what it gave the second.
#[derive(Clone, Copy)]
pub(crate) struct Held {
    pub pair: [usize; 2],
    /// On the first body, mm in the world.
    pub at: V,
    pub gap: f64,
    pub impulse: V,
}

/// How long a piece has stayed near one place.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Rest {
    ticks: u32,
    place: Isometry3<f64>,
}

/// Ticks for which every piece of a group that touches must stay within DRIFT (mm) before the group sleeps.
const CALM: u32 = 100;
const DRIFT: f64 = 0.01;

/// Which pieces sleep: those in groups that have long been still, and that neither the arm nor a moving piece is near.
/// They keep their places and what their contacts carry, and take no part in the solve.
fn asleep(rest: &mut Vec<Rest>, poses: &[Isometry3<f64>], bodies: &[Body], touches: &[Touch]) -> Vec<bool> {
    let n = poses.len();
    if rest.len() != n {
        *rest = poses.iter().map(|&place| Rest { ticks: 0, place }).collect();
    }
    for ((r, now), body) in rest.iter_mut().zip(poses).zip(bodies) {
        let turn = 2. * (r.place.rotation.inverse() * now.rotation).imag().norm();
        // No piece reaches much farther than 50 mm from its middle.
        let drift = (now.translation.vector - r.place.translation.vector).norm() + 50. * turn;
        if drift > DRIFT || body.velocity.norm() + 50. * body.spin.norm() > 1. {
            *r = Rest { ticks: 0, place: *now };
        } else {
            r.ticks = r.ticks.saturating_add(1);
        }
    }
    let mut group: Vec<usize> = (0..n).collect();
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    let fixed = |b: usize| b < n && bodies[b].inverse_mass == 0.;
    for t in touches {
        let [a, b] = t.pair.map(|b| b as usize);
        if b < n && !fixed(a) && !fixed(b) {
            let (a, b) = (root(&mut group, a), root(&mut group, b));
            group[a.max(b)] = a.min(b);
        }
    }
    let mut awake = vec![false; n];
    for i in (0..n).filter(|&i| !fixed(i) && rest[i].ticks < CALM) {
        awake[root(&mut group, i)] = true;
    }
    for t in touches.iter().filter(|t| t.pair[1] as usize >= n && !fixed(t.pair[0] as usize)) {
        awake[root(&mut group, t.pair[0] as usize)] = true;
    }
    (0..n).map(|i| !fixed(i) && !awake[root(&mut group, i)]).collect()
}

impl Memory {
    /// What the next ticks depend on, in a fixed order; and back.
    #[cfg(feature = "python")]
    pub fn save(&self) -> Option<Saved> {
        let mut impulses: Vec<_> = self.impulses.iter().map(|(k, x)| (*k, *x)).collect();
        impulses.sort_unstable_by_key(|x| x.0);
        self.finder.as_ref().map(|f| (f.save(), impulses, (self.changed, self.pull, self.rest.clone())))
    }
    #[cfg(feature = "python")]
    pub fn load((finder, impulses, (changed, pull, rest)): Saved) -> Self {
        Memory { finder: Some(fast_contacts::Finder::load(finder)), touches: Vec::new(), impulses: impulses.into_iter().collect(), changed, pull, rest, held: Vec::new(), asleep: 0 }
    }
}

#[cfg(feature = "python")]
pub(crate) type Saved = (fast_contacts::Saved, Vec<(([u32; 2], u32), Carried)>, (f64, [f64; 6], Vec<Rest>));

/// Impulse and torque that a point has given in the last tick, to be remembered.
type Carried = [V; 2];

/// Give what points that are gone have carried to the new points in about the same direction, or to all if none is new.
fn inherit(spots: &mut [Spot], fresh: &[bool], gone: impl Iterator<Item = Carried>) {
    for [x, torque] in gone {
        // With friction 1 a load leans by up to 45 degrees; a little more, as the normal turns between ticks.
        let along = |s: &Spot| V::from(s.normal).dot(&x) > 0.6 * x.norm();
        let any = spots.iter().zip(fresh).any(|(s, &f)| f && along(s));
        let heirs: Vec<usize> = (0..spots.len()).filter(|&i| along(&spots[i]) && (fresh[i] || !any)).collect();
        for &i in &heirs {
            (0..3).for_each(|k| spots[i].impulse[k] += x[k] / heirs.len() as f64);
            if spots[i].reach[0] > 0. {
                (0..3).for_each(|k| spots[i].couple[k] += torque[k] / heirs.len() as f64);
            }
        }
    }
}

/// The first link of the hand; the jaw is the next.
const GRIPPER: usize = 4;
/// Rolling (rad/s) below which its resistance falls in proportion: what should stand creeps by no more than this.
const ROLLS: f64 = 1e-3;

/// What slows two bodies that roll on each other with `spin`: a torque of `most` across the normal. It is a limit of its
/// own: as a part of the contact's friction the least rolling would use that up.
fn rolling_drag(most: f64, n: &V, spin: &V) -> Option<[f64; 6]> {
    let k = most / (spin - n * n.dot(spin)).norm().max(ROLLS);
    (most > 0.).then(|| [k * (1. - n.x * n.x), k * (1. - n.y * n.y), k * (1. - n.z * n.z), -k * n.x * n.y, -k * n.x * n.z, -k * n.y * n.z])
}

/// Overlap (mm) from which on two contacts of a pair that push against each other count as stuck.
const STUCK: f64 = 0.05;

/// Two bodies that reach into each other from opposite sides cannot come free by any motion: what is remembered of
/// their loads would grow against itself in every tick, until the piece is shot away. Their springs alone balance.
fn forget_stuck(spots: &mut [Spot]) {
    let deep = |s: &Spot| s.gap < -STUCK;
    let stuck = |s: &Spot, all: &[Spot]| deep(s) && all.iter().any(|o| deep(o) && V::from(s.normal).dot(&V::from(o.normal)) < -0.5);
    if spots.iter().any(|s| stuck(s, spots)) {
        spots.iter_mut().for_each(|s| (s.impulse, s.couple) = ([0.; 3], [0.; 3]));
    }
}

/// Processor time of this thread, microseconds.
pub(crate) fn busy() -> f64 {
    fast_contacts::busy() * 1e6
}

fn at_origin(v: &V, spin: &V, com: &V) -> [f64; 6] {
    let v = v - spin.cross(com);
    [v.x, v.y, v.z, spin.x, spin.y, spin.z]
}

/// Mass of a body about the common origin.
fn mass(b: &Body, com: &V) -> Six {
    let m = 1. / b.inverse_mass;
    let x = com.cross_matrix() * m;
    let turn = b.inverse_inertia.try_inverse().expect("a piece without inertia") - com.cross_matrix() * x;
    let mut out = [[0.; 6]; 6];
    for i in 0..3 {
        out[i][i] = m;
        for j in 0..3 {
            out[i][j + 3] = -x[(i, j)];
            out[i + 3][j] = x[(i, j)];
            out[i + 3][j + 3] = turn[(i, j)];
        }
    }
    out
}

/// Impulses up to this count as none in reports (0.08 mN over a tick).
const TRACE: f64 = 0.06;

fn links_of<'a>(robot: Option<&'a arm::coupled::Robot>, frames: &'a [Isometry3<f64>; 6]) -> fast_contacts::Links<'a> {
    match robot {
        Some(r) => fast_contacts::Links { shapes: r.link_shapes(), poses: frames, friction: std::array::from_fn(|i| r.link_friction(i)) },
        None => fast_contacts::Links { shapes: &[], poses: &[], friction: [0.; 6] },
    }
}

/// How far apart (mm) a link of the arm and a piece may be and still count as touching. A firm grip presses in by only 0.02 um,
/// less than the search is exact to: a brick held with 17 N was told as not touched in two of three ticks. In steady grips the
/// gap was up to 0.6 um; with 3 um hardly anything is told that is not pressed.
const TOUCHING: f64 = 3e-3;

/// Where bodies reach into each other at these poses (bodies, or body and link numbered after the bodies; with an arm only its
/// links, and also what they touch without overlap): what the step itself would find, but searched from nothing, so that
/// it changes and inherits nothing.
pub(crate) fn overlaps(geometry: &Geometry, poses: &[Isometry3<f64>], robot: Option<&arm::coupled::Robot>) -> Vec<Held> {
    let frames = robot.map_or([Isometry3::identity(); 6], |r| r.frames());
    let within = if robot.is_some() { TOUCHING } else { 0. };
    let mut touches = Vec::new();
    fast_contacts::Finder::query(geometry, poses, &links_of(robot, &frames), robot.is_some(), &mut touches);
    let mut found = Vec::new();
    for t in &touches {
        let pair = t.pair.map(|b| b as usize);
        let com = (poses[pair[0]] * geometry.center(pair[0])).coords;
        found.extend(t.points[..t.count as usize].iter().filter(|p| p.gap < within).map(|p| Held { pair, at: com + p.arms[0], gap: p.gap, impulse: V::zeros() }));
    }
    found
}

/// Take bodies apart that start out inside each other by more than `enough` (mm), before time runs: only their places
/// change. Returns the pairs, and how deep they were.
pub(crate) fn part_overlaps(geometry: &Geometry, poses: &mut [Isometry3<f64>], bodies: &mut [Body], dt: f64, enough: f64) -> Vec<(usize, usize, f64)> {
    let deep = |poses: &[Isometry3<f64>]| {
        let mut deep = std::collections::BTreeMap::new();
        for h in overlaps(geometry, poses, None).iter().filter(|h| h.gap < -enough) {
            let d = deep.entry(h.pair).or_insert(0f64);
            *d = d.max(-h.gap);
        }
        deep
    };
    let mut found = deep(poses);
    let speeds: Vec<(V, V)> = bodies.iter().map(|b| (b.velocity, b.spin)).collect();
    for _ in 0..PARTINGS {
        let now = deep(poses);
        if now.is_empty() {
            break;
        }
        now.into_iter().for_each(|(pair, d)| { found.entry(pair).or_insert(d); });
        // Without weight, and without speeds or loads from the pass before, contacts do nothing but push apart.
        bodies.iter_mut().for_each(|b| (b.velocity, b.spin) = (V::zeros(), V::zeros()));
        tick(geometry, poses, bodies, &mut Memory::default(), dt, V::zeros(), None, 0.);
    }
    bodies.iter_mut().zip(speeds).for_each(|(b, s)| (b.velocity, b.spin) = s);
    found.into_iter().map(|([a, b], d)| (a, b, d)).collect()
}
/// Each takes away about a tenth of an overlap.
const PARTINGS: usize = 200;

/// The order of elimination; that of the last solve if the same bodies touch.
fn order_of(nodes: usize, joined: Vec<(usize, usize)>) -> std::rc::Rc<Symbolic> {
    type Known = Option<(usize, Vec<(usize, usize)>, std::rc::Rc<Symbolic>)>;
    thread_local! { static LAST: RefCell<Known> = const { RefCell::new(None) }; }
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        match &*last {
            Some((n, j, s)) if *n == nodes && *j == joined => s.clone(),
            _ => {
                let s = std::rc::Rc::new(Symbolic::new(nodes, &joined));
                *last = Some((nodes, joined, s.clone()));
                s
            }
        }
    })
}

/// How far (mm) a piece may end inside another for want of a contact before the tick is done again.
const THROUGH: f64 = 0.05;

/// What a tick that is done again takes over from its first go: how far each body went (mm), which are searched for that
/// far now; the joints' speeds before, for the arm is prepared only once; and which pieces sleep.
struct Again {
    ways: Vec<f64>,
    before: arm::dynamics::Q,
    asleep: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tick(geometry: &Geometry, poses: &mut [Isometry3<f64>], bodies: &mut [Body], memory: &mut Memory, dt: f64, gravity: V, mut robot: Option<&mut arm::coupled::Robot>, t: f64) -> f32 {
    // A piece that is struck may go farther within the tick than its contacts were searched for: it would end inside
    // whatever is there. Then the tick is done again from its start with those contacts too.
    match go(geometry, poses, bodies, memory, dt, gravity, robot.as_deref_mut(), t, None) {
        Ok(deepest) => deepest,
        Err(again) => go(geometry, poses, bodies, memory, dt, gravity, robot, t, Some(again)).unwrap_or_else(|_| unreachable!("a tick is done again once")),
    }
}

#[allow(clippy::too_many_arguments)]
fn go(geometry: &Geometry, poses: &mut [Isometry3<f64>], bodies: &mut [Body], memory: &mut Memory, dt: f64, gravity: V, mut robot: Option<&mut arm::coupled::Robot>, t: f64, again: Option<Again>) -> Result<f32, Again> {
    let o = settings();
    let n = poses.len();
    let clock = busy();
    let t_now = t;
    // A piece's inertia turns with it.
    for (b, body) in bodies.iter_mut().enumerate().skip(1).filter(|(_, x)| x.inverse_mass != 0.) {
        let turn = poses[b].rotation.to_rotation_matrix().into_inner();
        body.inverse_inertia = turn * geometry.inertia(b) * turn.transpose();
    }
    let Memory { finder, touches, impulses, changed, pull, rest, held, asleep: sleepers } = memory;
    let frames = robot.as_ref().map_or([Isometry3::identity(); 6], |r| r.frames());
    let links = links_of(robot.as_deref(), &frames);
    static BOUND: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let bound = *BOUND.get_or_init(|| std::env::var("LEGOPHYS_CONTACT_BOUND").ok().and_then(|v| v.parse().ok()).unwrap_or(0.1));
    let finder_before = finder.as_ref().map_or(0, |f| f.bodies());
    if finder_before != n + links.shapes.len() {
        // The arm's links are numbered after the pieces: with other pieces the old numbers mean nothing.
        impulses.clear();
    }
    finder.get_or_insert_with(|| fast_contacts::Finder::new(bound)).find(geometry, poses, &links, again.as_ref().map(|a| &a.ways[..]), touches);
    let searched = busy();
    let asleep = match &again {
        Some(a) => a.asleep.clone(),
        None if o.sleep => asleep(rest, poses, bodies, touches),
        None => vec![false; n],
    };
    *sleepers = asleep.iter().filter(|&&a| a).count();
    let idle = |t: &Touch| (t.pair[1] as usize) < n && t.pair.iter().any(|&b| asleep[b as usize]);
    let still: Vec<Touch> = touches.iter().filter(|t| idle(t)).cloned().collect();
    touches.retain(|t| !idle(t));
    for b in (0..n).filter(|&b| asleep[b]) {
        (bodies[b].velocity, bodies[b].spin) = (V::zeros(), V::zeros());
    }
    // Without an arm its place in the equations is taken by joints that nothing moves.
    let (mut before, mut free, mut joints) = (arm::dynamics::Q::zeros(), arm::dynamics::Q::zeros(), rapier3d::na::Matrix6::identity());
    if let Some(robot) = &mut robot {
        if let Some(a) = &again {
            before = a.before;
        } else {
            before = robot.direct().0;
            robot.prepare(t, dt, poses);
        }
        let (speeds, inverse) = robot.direct();
        (free, joints) = (speeds, inverse.try_inverse().expect("the arm's mass matrix"));
    }
    let armed = busy();

    let mut node = vec![FIXED; n];
    let members: Vec<usize> = (1..n).filter(|&b| bodies[b].inverse_mass != 0. && !asleep[b]).collect();
    members.iter().enumerate().for_each(|(k, &b)| node[b] = k);
    let arm = members.len();
    let mut com: Vec<V> = (0..n).map(|b| (poses[b] * geometry.center(b)).coords).collect();
    let origin = members.iter().map(|&b| com[b]).sum::<V>() / members.len().max(1) as f64;
    com.iter_mut().for_each(|c| *c -= origin);
    let mut p = Problem { mass: Vec::with_capacity(arm + 1), free: Vec::with_capacity(arm + 1), pairs: Vec::with_capacity(touches.len()), spots: Vec::with_capacity(4 * touches.len()) };
    let mut u = Vec::with_capacity(arm + 1);
    for &b in &members {
        let x = &bodies[b];
        p.mass.push(mass(x, &com[b]));
        u.push(at_origin(&x.velocity, &x.spin, &com[b]));
        p.free.push(at_origin(&(x.velocity + gravity * dt), &x.spin, &com[b]));
    }
    p.mass.push(std::array::from_fn(|i| std::array::from_fn(|j| joints[(i, j)])));
    p.free.push(free.into());
    u.push(before.into());
    let speeds: [Six; 6] = std::array::from_fn(|i| arm::coupled::Robot::link_speed(&frames, i, &origin));
    // Last impulses by pair. A point that is new takes over what points that are gone have carried between the same two
    // bodies in about the same direction: friction is bound by the last load, and a brick that slides fast gets new
    // points in every tick.
    let mut last: HashMap<[u32; 2], Vec<(u32, Carried)>> = HashMap::with_capacity(touches.len());
    let carried: Vec<(([u32; 2], u32), Carried)> = still.iter().flat_map(|t| t.points[..t.count as usize].iter().map(|s| (t.pair, s.id))).filter_map(|k| impulses.get(&k).map(|x| (k, *x))).collect();
    // Copied, not taken: should the tick be done again, it needs them once more.
    for (&(pair, id), &x) in impulses.iter() {
        last.entry(pair).or_default().push((id, x));
    }
    let mut first = 0;
    while first < touches.len() {
        let pair = touches[first].pair;
        let end = first + touches[first..].iter().take_while(|t| t.pair == pair).count();
        let mut known = last.remove(&pair).unwrap_or_default();
        known.sort_unstable_by_key(|k| k.0);
        let [a, b] = pair.map(|b| b as usize);
        let link = b.checked_sub(n);
        let nodes = [node[a], if link.is_some() { arm } else { node[b] }];
        let begin = p.spots.len();
        let reach = if link.is_some_and(|l| l >= GRIPPER) && a != 0 { o.reach } else { [0.; 2] };
        let mut fresh = Vec::new();
        for touch in &touches[first..end] {
            let from = p.spots.len();
            for s in &touch.points[..touch.count as usize] {
                let at = known.iter().position(|k| k.0 == s.id);
                fresh.push(at.is_none());
                let [impulse, couple] = at.map_or_else(|| [V::zeros(); 2], |i| known.swap_remove(i).1);
                p.spots.push(Spot { at: (com[a] + s.arms[0]).into(), normal: touch.normal.into(), gap: s.gap, stiff: match link { Some(_) if node[a] == FIXED => o.firm, Some(_) => o.grip, None => 1. }, mu: touch.friction, impulse: impulse.into(), damp: if link.is_none() { 0. } else if node[a] == FIXED { o.firm_damp } else { o.damp } * dt / arm::coupled::BRICK_KG, kept: [0.; 3], reach, couple: couple.into(), kept_couple: [0.; 3] });
            }
            p.pairs.push(Couple { nodes, link: link.map(|l| Box::new(speeds[l])), spots: from..p.spots.len(), drag: None });
        }
        inherit(&mut p.spots[begin..], &fresh, known.into_iter().map(|k| k.1));
        forget_stuck(&mut p.spots[begin..]);
        let resistance = if link.is_none() && o.rolling { geometry.rolling_resistance(a).max(geometry.rolling_resistance(b)) } else { 0. };
        if resistance > 0. {
            let spin = bodies[b].spin - bodies[a].spin;
            for c in p.pairs.iter_mut().rev().take(end - first) {
                let spots = &p.spots[c.spots.clone()];
                c.drag = spots.first().and_then(|s| rolling_drag(resistance * spots.iter().map(|s| crate::soft::dot(&s.impulse, &s.normal).max(0.)).sum::<f64>(), &V::from(s.normal), &spin));
            }
        }
        first = end;
    }
    let mut keys: Vec<([u32; 2], u32)> = touches.iter().flat_map(|t| t.points[..t.count as usize].iter().map(|s| (t.pair, s.id))).collect();
    // The arm against itself: both sides move with the joints.
    let own = robot.as_mut().map_or_else(Vec::new, |r| r.self_touches(&frames, finder.as_ref().map_or(&[], |f| f.thin())));
    for (k, (i, j, normal, gap, point, sub)) in own.iter().enumerate() {
        let pair = [(n + i) as u32, (n + j) as u32];
        let first = k == 0 || (own[k - 1].0, own[k - 1].1) != (*i, *j);
        if first {
            let link: Six = std::array::from_fn(|r| std::array::from_fn(|c| speeds[*j][r][c] - speeds[*i][r][c]));
            p.pairs.push(Couple { nodes: [FIXED, arm], link: Some(Box::new(link)), spots: p.spots.len()..p.spots.len(), drag: None });
        }
        p.spots.push(Spot { at: (point - origin).into(), normal: (*normal).into(), gap: *gap, stiff: o.firm, mu: 1., impulse: [0.; 3], damp: o.firm_damp * dt / arm::coupled::BRICK_KG, kept: [0.; 3], reach: [0.; 2], couple: [0.; 3], kept_couple: [0.; 3] });
        let here = p.pairs.last_mut().unwrap();
        here.spots.end += 1;
        keys.push((pair, sub[2]));
        if own.get(k + 1).is_none_or(|next| (next.0, next.1) != (*i, *j)) {
            let mut gone = last.remove(&pair).unwrap_or_default();
            gone.sort_unstable_by_key(|k| k.0);
            let spots = p.pairs.last().unwrap().spots.clone();
            let fresh: Vec<bool> = spots.clone().zip(&keys[keys.len() - spots.len()..]).map(|(s, key)| {
                let at = gone.iter().position(|g| g.0 == key.1);
                if let Some(at) = at { p.spots[s].impulse = gone.remove(at).1[0].into(); }
                at.is_none()
            }).collect();
            inherit(&mut p.spots[spots], &fresh, gone.into_iter().map(|k| k.1));
        }
    }
    let built = busy();
    let order = order_of(arm + 1, p.joined());
    let ordered = busy();
    let mut deep = (0., 0);
    for (i, s) in p.spots.iter().enumerate() {
        if s.gap < deep.0 {
            deep = (s.gap, i);
        }
    }
    if o.log > 0 && deep.0 < -2. && p.pairs[..touches.len()].last().is_some_and(|c| deep.1 < c.spots.end) {
        let k = p.pairs.iter().position(|c| c.spots.contains(&deep.1)).unwrap();
        let (t, i) = (&touches[k], deep.1 - p.pairs[k].spots.start);
        let place = |b: u32| if (b as usize) < n { poses[b as usize] } else { frames[b as usize - n] };
        let apart = (place(t.pair[0]).translation.vector - place(t.pair[1]).translation.vector).norm();
        eprintln!("DEEP tick {} pair {:?} gap {:.2} id {} normal {:.2?} arms {:.1?} {:.1?} centres apart {apart:.1} speeds {:.0?}", (t_now / dt).round(), t.pair, deep.0, t.points[i].id, t.normal.as_slice(),
            t.points[i].arms[0].as_slice(), t.points[i].arms[1].as_slice(), t.pair.map(|b| if (b as usize) < n { bodies[b as usize].velocity.norm() } else { 0. }));
    }
    let law = Law { weight: o.stiffness * dt * dt / arm::coupled::BRICK_KG, ease: o.ease, hair: o.hair, step: dt, keep: o.keep };
    let start = u.clone();
    // The less there is to do, the nearer to its answer this one starts: the less the last tick changed, and the less of
    // the speed at which points close exceeds what their gaps allow.
    let closing = p.point_speeds(&u).iter().zip(&p.spots).map(|(v, s)| -crate::soft::dot(v, &s.normal) - s.gap.max(0.) / dt).fold(0., f64::max);
    let near = if o.calm > 0. { (changed.max(closing) / o.calm).clamp(1e-3, 1.) } else { 1. };
    let path = Path { near: (o.path.begin * near).max(o.path.least), neat: o.path.neat * 1e3 * dt / arm::coupled::BRICK_KG, ..o.path };
    // Dry friction of the joints within the solve: a joint is held until that takes more than its friction, then its friction
    // is a fixed pull against the motion. Which of the two follows from the last tick. Held means what it pulled then and a
    // drag that takes any change: with the drag alone a joint crept for as long as it bore a load, and what the hand held
    // crept with it.
    let limit = if crate::joints_in_solve() { robot.as_ref().map_or(0., |r| r.joint_friction()) * dt / (arm::coupled::BRICK_KG * 1e-6) } else { 0. };
    let drag: [f64; 6] = std::array::from_fn(|i| 1e3 * joints[(i, i)]);
    if limit > 0. {
        let (mut m, mut push) = (joints, joints * rapier3d::na::SVector::<f64, 6>::from(p.free[arm]));
        for i in 0..6 {
            push[i] += pull[i];
            if pull[i].abs() < limit { m[(i, i)] += drag[i]; }
        }
        p.mass[arm] = std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)]));
        p.free[arm] = m.cholesky().expect("the arm's mass matrix").solve(&push).into();
    }
    let started = o.dump.as_ref().map(|_| dump(&p, &u));
    let cost = p.solve(&law, &path, &mut u, &order);
    if again.is_none() {
        let mut ways = vec![0.; n];
        for (k, &b) in members.iter().enumerate() {
            let spin = V::new(u[k][3], u[k][4], u[k][5]);
            let (now, turn) = ((V::new(u[k][0], u[k][1], u[k][2]) + spin.cross(&com[b])).norm() * dt, spin.norm() * dt);
            let (was, turned) = (bodies[b].velocity.norm() * dt, bodies[b].spin.norm() * dt);
            // Looked for: as far as it went in the last tick, and a margin. No piece reaches farther than 120 mm.
            if now - was + 120. * (turn - turned).max(0.) > fast_contacts::MARGIN {
                let half = f64::from(geometry.shape(b).compute_local_aabb().half_extents().norm());
                if now - was + half * (turn - turned) > fast_contacts::MARGIN {
                    ways[b] = now + half * turn;
                }
            }
        }
        if ways.iter().any(|&w| w > 0.) {
            // It matters only if such a piece would go through something that its contacts did not have.
            let mut more = Vec::new();
            finder.as_mut().expect("just used").find(geometry, poses, &links_of(robot.as_deref(), &frames), Some(&ways), &mut more);
            let speed = |b: usize, at: &V| {
                let s = if b >= n { crate::soft::times(&speeds[b - n], &u[arm]) } else if node[b] == FIXED { [0.; 6] } else { u[node[b]] };
                V::new(s[0], s[1], s[2]) + V::new(s[3], s[4], s[5]).cross(at)
            };
            let through = more.iter().filter(|t| t.pair.iter().any(|&b| ways.get(b as usize).is_some_and(|&w| w > 0.))).any(|t| {
                let [a, b] = t.pair.map(|b| b as usize);
                let known: Vec<u32> = touches.iter().filter(|o| o.pair == t.pair).flat_map(|o| o.points[..o.count as usize].iter().map(|s| s.id)).collect();
                t.points[..t.count as usize].iter().filter(|s| !known.contains(&s.id)).any(|s| {
                    let at = com[a] + s.arms[0];
                    s.gap + t.normal.dot(&(speed(b, &at) - speed(a, &at))) * dt < -THROUGH
                })
            });
            if through {
                return Err(Again { ways, before, asleep });
            }
        }
    }
    for (i, v) in u[arm].iter().enumerate().filter(|_| limit > 0.) {
        if pull[i].abs() >= limit {
            if v * pull[i] > 0. { pull[i] = 0.; }
        } else {
            pull[i] = (pull[i] - drag[i] * v).clamp(-limit, limit);
        }
    }
    let changes: Vec<[f64; 6]> = u.iter().zip(&start).map(|(a, b)| std::array::from_fn(|k| a[k] - b[k])).collect();
    *changed = p.point_speeds(&changes).iter().map(|v| v.iter().map(|x| x * x).sum::<f64>()).fold(0., f64::max).sqrt();
    let solved = busy();
    if let (Some(folder), Some(text)) = (&o.dump, started) {
        let tick = (t_now / dt).round() as usize;
        if if o.trouble > 0. { cost.change > o.trouble } else { tick % 25 == 0 } {
            std::fs::write(format!("{folder}/{tick:06}.txt"), text).unwrap();
        }
    }

    impulses.clear();
    impulses.extend(carried);
    impulses.extend(keys.into_iter().zip(&p.spots).map(|(id, s)| (id, [V::from(s.kept), V::from(s.kept_couple)])));
    // For those who ask what touches. The solver leaves a trace of load on every point that is near.
    held.clear();
    let place = |t: &Touch, s: &crate::fast_touch::Spot, impulse: V| {
        let pair = t.pair.map(|b| b as usize);
        Held { pair, at: com[pair[0]] + s.arms[0] + origin, gap: s.gap, impulse: if impulse.norm() > TRACE { impulse } else { V::zeros() } }
    };
    for t in &still {
        held.extend(t.points[..t.count as usize].iter().map(|s| place(t, s, impulses.get(&(t.pair, s.id)).map_or(V::zeros(), |x| x[0]))));
    }
    for (t, c) in touches.iter().zip(&p.pairs) {
        held.extend(t.points[..t.count as usize].iter().zip(&p.spots[c.spots.clone()]).map(|(s, x)| place(t, s, V::from(x.impulse))));
    }
    let led = crate::impulse_ledger::active();
    if led {
        use crate::impulse_ledger::Endpoint;
        crate::impulse_ledger::gravity(bodies, gravity, dt);
        for t in &still {
            let [a, b] = t.pair.map(|b| b as usize);
            let compound = |b: usize| geometry.shape(b).as_compound().is_some();
            for s in &t.points[..t.count as usize] {
                let Some([impulse, _]) = impulses.get(&(t.pair, s.id)).filter(|x| x[0].norm() > TRACE) else { continue };
                crate::impulse_ledger::pair("pile_realtime", "solver_final", Endpoint::body(a, None, compound(a)), Endpoint::body(b, None, compound(b)), com[a] + s.arms[0] + origin, s.arms, t.normal, s.gap, s.gap > 0.005, *impulse, V::zeros());
            }
        }
        for (t, c) in touches.iter().zip(&p.pairs) {
            let [a, b] = t.pair.map(|b| b as usize);
            for (s, x) in t.points[..t.count as usize].iter().zip(&p.spots[c.spots.clone()]).filter(|(_, x)| V::from(x.impulse).norm() > TRACE) {
                let (point, impulse) = (com[a] + s.arms[0] + origin, V::from(x.impulse));
                let compound = |b: usize| geometry.shape(b).as_compound().is_some();
                if b >= n {
                    crate::impulse_ledger::pair("arm_body_realtime", "solver_final", Endpoint::arm(b - n, None, true), Endpoint::body(a, None, compound(a)), point, [s.arms[1], s.arms[0]], -t.normal, s.gap, s.gap > 0.005, -impulse, -V::from(x.couple));
                } else {
                    crate::impulse_ledger::pair("pile_realtime", "solver_final", Endpoint::body(a, None, compound(a)), Endpoint::body(b, None, compound(b)), point, s.arms, t.normal, s.gap, s.gap > 0.005, impulse, V::zeros());
                }
            }
        }
        for ((i, j, normal, gap, point, sub), x) in own.iter().zip(&p.spots[p.spots.len() - own.len()..]).filter(|(_, x)| V::from(x.impulse).norm() > TRACE) {
            crate::impulse_ledger::pair("arm_self_realtime", "solver_final", Endpoint::arm(*i, Some(sub[0]), true), Endpoint::arm(*j, Some(sub[1]), true), *point,
                [point - frames[*i].translation.vector, point - frames[*j].translation.vector], *normal, *gap, *gap > 0.005, V::from(x.impulse), V::zeros());
        }
    }
    let at_arm: Vec<_> = touches.iter().zip(&p.pairs).filter(|(t, _)| t.pair[1] as usize >= n).flat_map(|(t, c)| {
        let [a, b] = t.pair.map(|b| b as usize);
        let (com, origin) = (&com, &origin);
        t.points[..t.count as usize].iter().zip(&p.spots[c.spots.clone()]).map(move |(s, x)| {
            let impulse = V::from(x.impulse);
            (b - n, a, -t.normal, if impulse.norm() > TRACE { -impulse } else { V::zeros() }, s.gap, com[a] + s.arms[0] + origin)
        })
    }).collect();
    for (k, &b) in members.iter().enumerate() {
        let spin = V::new(u[k][3], u[k][4], u[k][5]);
        let velocity = V::new(u[k][0], u[k][1], u[k][2]) + spin.cross(&com[b]);
        bodies[b].spin = spin;
        bodies[b].velocity = velocity;
        let centre = geometry.center(b);
        let middle = poses[b] * centre + velocity * dt;
        poses[b].rotation = UnitQuaternion::from_scaled_axis(spin * dt) * poses[b].rotation;
        poses[b].translation.vector = middle.coords - poses[b].rotation * centre.coords;
    }
    if let Some(robot) = robot {
        robot.integrate(dt, u[arm].into());
        robot.record(&frames, dt, at_arm.into_iter());
    }
    let deepest = p.spots.iter().fold(0f64, |d, s| d.max(-s.gap));
    if o.watch > 0 {
        for ((i, j, normal, gap, _, sub), x) in own.iter().zip(&p.spots[p.spots.len() - own.len()..]).filter(|((i, j, ..), _)| [n + i, n + j].contains(&o.watch)) {
            eprintln!("WATCH {} {:?} parts {sub:?} gap {gap:.4} at {:.2?} n {:.2?} impulse {:.1?} kept {:.1?}", (t_now / dt).round(), [n + i, n + j], x.at, normal.as_slice(), x.impulse, x.kept);
        }
        for (t, c) in touches.iter().zip(&p.pairs).filter(|(t, _)| t.pair.contains(&(o.watch as u32))) {
            for (s, x) in t.points[..t.count as usize].iter().zip(&p.spots[c.spots.clone()]) {
                eprintln!("WATCH {} {:?} id {} mu {:.2} gap {:.4} at {:.5?} n {:.5?} impulse {:.4?}", (t_now / dt).round(), t.pair, s.id, x.mu, s.gap, x.at, x.normal, x.impulse);
            }
        }
    }
    if o.log > 0 {
        let hand: V = touches.iter().zip(&p.pairs).filter(|(t, _)| t.pair[1] as usize >= n).flat_map(|(_, c)| &p.spots[c.spots.clone()]).map(|s| V::from(s.impulse)).sum();
        let newtons = hand.norm() * arm::coupled::BRICK_KG * 1e-3 / dt;
        let done = busy();
        log(o.log, [cost.steps as f64, cost.missed, p.spots.len() as f64, p.pairs.len() as f64, order.blocks() as f64, cost.change, newtons,
            searched - clock, armed - searched, built - armed + done - solved, ordered - built, cost.assembly, cost.factor, cost.rest, done - clock], deepest * 1e3);
    }
    Ok(deepest as f32)
}

/// Write every 25th problem for experiments with solvers: sizes, then a line per node, pair and spot.
fn dump(p: &Problem, u: &[[f64; 6]]) -> String {
    use std::fmt::Write;
    let line = |x: &mut dyn Iterator<Item = f64>| x.map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ");
    let mut s = format!("{} {} {}\n", p.mass.len(), p.pairs.len(), p.spots.len());
    for i in 0..p.mass.len() {
        writeln!(s, "{}", line(&mut u[i].iter().chain(&p.free[i]).chain(p.mass[i].iter().flatten()).copied())).unwrap();
    }
    for c in &p.pairs {
        let node = |n: usize| if n == FIXED { -1. } else { n as f64 };
        let head = [node(c.nodes[0]), node(c.nodes[1]), c.spots.start as f64, c.spots.end as f64];
        let link: Vec<f64> = c.link.iter().flat_map(|l| l.iter().flatten().copied()).collect();
        writeln!(s, "{}", line(&mut head.into_iter().chain(link))).unwrap();
    }
    for x in &p.spots {
        writeln!(s, "{}", line(&mut x.at.into_iter().chain(x.normal).chain([x.gap, x.mu]).chain(x.impulse).chain([x.damp]).chain(x.reach).chain(x.couple))).unwrap();
    }
    s
}

/// Print the mean of every `every` ticks.
fn log(every: usize, now: [f64; 15], deepest: f64) {
    thread_local! { static SUMS: RefCell<(usize, [f64; 15], f64, f64)> = const { RefCell::new((0, [0.; 15], 0., 0.)) }; }
    SUMS.with(|s| {
        let (ticks, sums, worst, most) = &mut *s.borrow_mut();
        *ticks += 1;
        sums.iter_mut().zip(now).for_each(|(s, x)| *s += x);
        *worst = worst.max(deepest);
        *most = most.max(now[0]);
        if *ticks == every {
            let m = sums.map(|x| x / every as f64);
            eprintln!("SOFT steps {:.1} (most {most:.0}) missed {:.1} points {:.0} planes {:.0} blocks {:.0} last change {:.3} mm/s hand {:.1} N | us: search {:.0} arm {:.0} build {:.0} order {:.0} assembly {:.0} factor {:.0} rest {:.0} whole {:.0} | deepest {worst:.0} um",
                m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14]);
            *ticks = 0;
            *sums = [0.; 15];
            *worst = 0.;
            *most = 0.;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Height (mm) and speeds of a stick after it has fallen on one end, the whole scene turned about the vertical.
    fn fallen(turned: f64) -> [f64; 5] {
        let shape = SharedShape::cuboid(16., 4., 2.);
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let annuli = crate::collision::Annuli::new();
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part { shape: shape.clone(), annuli: annuli.clone(), center: mass.local_com.cast(), inverse_inertia: inertia, friction: 0.5, rolling_resistance: 0. }];
        let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia, parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID };
        let turn = UnitQuaternion::from_axis_angle(&V::z_axis(), turned);
        let tilt = UnitQuaternion::from_axis_angle(&V::y_axis(), 0.4);
        let mut poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::from_parts(V::new(0., 0., 12.).into(), turn * tilt)];
        // Bodies start with the inertia that their parts have in their own axes, as a world is built.
        let mut bodies: Vec<_> = [(0., M::zeros()), (1., inertia)].map(|(inverse_mass, inverse_inertia)| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia }).into();
        let mut memory = Memory::default();
        for k in 0..25 {
            tick(&geometry, &mut poses, &mut bodies, &mut memory, 0.002, V::new(0., 0., -9810.), None, k as f64 * 0.002);
        }
        let (v, w) = (turn.inverse() * bodies[1].velocity, turn.inverse() * bodies[1].spin);
        [poses[1].translation.z, v.x, v.z, w.x, w.y]
    }

    #[test]
    fn a_piece_falls_the_same_whichever_way_it_is_turned() {
        let straight = fallen(0.);
        assert!(straight[4].abs() > 1., "the stick must have struck the table with one end: {straight:?}");
        for turned in [0.7, 1.5707963, 2.9] {
            let other = fallen(turned);
            for (a, b) in straight.iter().zip(&other) {
                assert!((a - b).abs() < 0.02 * (1. + a.abs()), "turned by {turned}: {other:?} instead of {straight:?}");
            }
        }
    }

    #[test]
    fn a_rolling_body_is_slowed_by_load_times_resistance_and_no_more() {
        // A load of 4 at 0.01 mm takes 0.04 of the turning impulse in a tick, across the normal only.
        let (n, spin) = (V::z(), V::new(3., 4., 7.));
        let drag = super::rolling_drag(0.04, &n, &spin);
        let pair = Couple { nodes: [FIXED, 0], link: None, spots: 0..0, drag };
        let torque = pair.dragged(&spin.into());
        assert!((torque[0] - 0.04 * 0.6).abs() < 1e-12 && (torque[1] - 0.04 * 0.8).abs() < 1e-12 && torque[2] == 0., "{torque:?}");
        // What stands is held against all but a creep, and no load gives nothing.
        let torque = Couple { nodes: [FIXED, 0], link: None, spots: 0..0, drag: super::rolling_drag(0.04, &n, &V::zeros()) }.dragged(&[1e-3, 0., 0.]);
        assert!((torque[0] - 0.04).abs() < 1e-12, "{torque:?}");
        assert!(super::rolling_drag(0., &n, &spin).is_none());
    }

    #[test]
    fn only_bodies_stuck_from_both_sides_forget_their_loads() {
        let spot = |up: f64, gap: f64| Spot { at: [0.; 3], normal: [0., 0., up], gap, stiff: 1., mu: 0.5, impulse: [0., 0., 10. * up], damp: 0., kept: [0.; 3], reach: [0.; 2], couple: [0.; 3], kept_couple: [0.; 3] };
        let loads = |mut spots: Vec<Spot>| {
            forget_stuck(&mut spots);
            spots.iter().map(|s| s.impulse[2].abs()).collect::<Vec<_>>()
        };
        assert_eq!(loads(vec![spot(1., -0.6), spot(-1., -0.4)]), [0., 0.]);
        // Pressed deep from one side, or held in a slot that fits: every load stays.
        assert_eq!(loads(vec![spot(1., -0.6), spot(1., -0.4)]), [10., 10.]);
        assert_eq!(loads(vec![spot(1., -0.6), spot(-1., -0.001)]), [10., 10.]);
    }
}
