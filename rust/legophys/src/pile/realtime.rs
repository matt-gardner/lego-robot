//! The real-time step (LEGOPHYS_REALTIME=1): one implicit step per tick for the pile and the arm together (src/soft.rs).
use super::*;
use crate::newton::{Six, FIXED};
use crate::soft::{Law, Pair as Couple, Problem, Spot};
use std::cell::RefCell;

struct Settings {
    /// Stiffness of a contact point, N/m.
    stiffness: f64,
    ease: f64,
    steps: usize,
    settled: f64,
    log: bool,
    follow: usize,
    round: f64,
    shrink: f64,
}

fn settings() -> &'static Settings {
    static S: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    let setting = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    S.get_or_init(|| Settings {
        stiffness: setting("LEGOPHYS_SOFT_K", 1e6),
        ease: setting("LEGOPHYS_SOFT_EASE", 4e-3),
        steps: setting("LEGOPHYS_SOFT_STEPS", 6.) as usize,
        settled: setting("LEGOPHYS_SOFT_SETTLED", 0.05),
        log: crate::env_on("LEGOPHYS_SOFT_LOG"),
        follow: setting("LEGOPHYS_SOFT_FOLLOW", 0.) as usize,
        round: setting("LEGOPHYS_SOFT_ROUND", 0.3),
        shrink: setting("LEGOPHYS_SOFT_SHRINK", 0.3),
    })
}

/// Sums over ticks for the log: ticks, steps, searches, points, pairs, then microseconds.
#[derive(Default)]
struct Sums([f64; 14]);
thread_local! { static SUMS: RefCell<Sums> = RefCell::default(); }

/// Ticks per line of the log.
fn every() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_SOFT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(100.))
}

fn at_origin(v: &V, spin: &V, com: &V) -> [f64; 6] {
    let v = v - spin.cross(com);
    [v.x, v.y, v.z, spin.x, spin.y, spin.z]
}

/// Mass of a body about the common origin.
fn mass(b: &Body, com: &V) -> Option<Six> {
    let m = 1. / b.inverse_mass;
    let x = com.cross_matrix() * m;
    let turn = b.inverse_inertia.try_inverse()? - com.cross_matrix() * x;
    let mut out = [[0.; 6]; 6];
    for i in 0..3 {
        out[i][i] = m;
        for j in 0..3 {
            out[i][j + 3] = -x[(i, j)];
            out[i + 3][j] = x[(i, j)];
            out[i + 3][j + 3] = turn[(i, j)];
        }
    }
    Some(out)
}

/// Solve one tick. The bodies' speeds have gravity in them but no contact; the arm's have its warm start.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve(bodies: &mut [Body], contacts: &mut [Contact], gaps: &[f64], robot: &mut arm::coupled::Robot, poses: &[Isometry3<f64>], geometry: &Geometry, gravity: V, dt: f64, search: f64, arm_search: f64) {
    let o = settings();
    let began = Instant::now();
    let n = bodies.len();
    let (warm, _, touches) = robot.direct();
    robot.nudge(&touches.iter().flat_map(|t| [-t.impulse, -t.torque]).collect::<Vec<_>>(), bodies);
    let (free, inverse, _) = robot.direct();
    let mut node = vec![FIXED; n];
    let members: Vec<usize> = (1..n).filter(|&b| bodies[b].inverse_mass != 0.).collect();
    members.iter().enumerate().for_each(|(k, &b)| node[b] = k);
    let arm = members.len();
    let whole: Vec<V> = (0..n).map(|b| (poses[b] * geometry.center(b)).coords).collect();
    let origin = members.iter().map(|&b| whole[b]).sum::<V>() / members.len().max(1) as f64;
    let com: Vec<V> = whole.iter().map(|c| c - origin).collect();
    let mut p = Problem { mass: Vec::with_capacity(arm + 1), free: Vec::with_capacity(arm + 1), pairs: Vec::new(), spots: Vec::with_capacity(contacts.len() + touches.len()) };
    let mut u = Vec::with_capacity(arm + 1);
    for &b in &members {
        let x = &bodies[b];
        p.mass.push(mass(x, &com[b]).expect("a piece without inertia"));
        p.free.push(at_origin(&x.velocity, &x.spin, &com[b]));
        u.push(at_origin(&(x.velocity - gravity * dt), &x.spin, &com[b]));
    }
    let joints = inverse.try_inverse().expect("arm mass");
    p.mass.push(std::array::from_fn(|i| std::array::from_fn(|j| joints[(i, j)])));
    p.free.push(free.into());
    u.push(warm.into());
    for (c, &gap) in contacts.iter().zip(gaps) {
        let nodes = c.pair.map(|b| node[b]);
        let i = p.spots.len();
        match p.pairs.last_mut() {
            Some(last) if last.nodes == nodes => last.spots.end += 1,
            _ => p.pairs.push(Couple { nodes, link: None, spots: i..i + 1 }),
        }
        p.spots.push(Spot { at: (com[c.pair[1]] + c.arms[1]).into(), normal: c.normal.into(), gap, mu: c.friction, impulse: c.impulse.into() });
    }
    let mut last = (usize::MAX, usize::MAX);
    for t in &touches {
        // Rows between two links have no body and are taken one by one.
        let own = t.link >= 6;
        let at = if own { V::zeros() } else { com[t.body] + t.arm };
        let i = p.spots.len();
        if !own && last == (t.link, t.body) {
            p.pairs.last_mut().unwrap().spots.end += 1;
        } else {
            let mut link = [[0.; 6]; 6];
            for j in 0..6 {
                let turn: V = if own { V::zeros() } else { t.angular.column(j).into() };
                let v: V = t.jac.column(j) - turn.cross(&at);
                (0..3).for_each(|k| { link[k][j] = v[k]; link[k + 3][j] = turn[k]; });
            }
            p.pairs.push(Couple { nodes: [node[t.body], arm], link: Some(Box::new(link)), spots: i..i + 1 });
            last = (t.link, t.body);
        }
        p.spots.push(Spot { at: at.into(), normal: (-t.normal).into(), gap: t.gap, mu: t.mu, impulse: (-t.impulse).into() });
    }
    let built = began.elapsed().as_secs_f64() * 1e6;
    let order = direct::order(arm + 1, p.joined());
    let ordered = began.elapsed().as_secs_f64() * 1e6 - built;
    let law = Law { weight: o.stiffness * dt * dt / arm::coupled::BRICK_KG, ease: o.ease, step: dt, round: o.round, shrink: o.shrink, follow: o.follow, trace: o.log && every() == 1. };
    let cost = p.solve(&law, &mut u, &order, o.steps, o.settled);
    let after = Instant::now();
    for (k, &b) in members.iter().enumerate() {
        let spin = V::new(u[k][3], u[k][4], u[k][5]);
        bodies[b].spin = spin;
        bodies[b].velocity = V::new(u[k][0], u[k][1], u[k][2]) + spin.cross(&com[b]);
    }
    let (own, arms) = p.spots.split_at(contacts.len());
    contacts.iter_mut().zip(own).for_each(|(c, s)| c.impulse = V::from(s.impulse));
    robot.take_direct(u[arm].into(), arms.iter().map(|s| (-V::from(s.impulse), V::zeros())));
    if o.log {
        SUMS.with(|s| {
            let s = &mut s.borrow_mut().0;
            let deepest = p.spots.iter().fold(0f64, |d, s| d.max(-s.gap)) * 1e3;
            s[13] = s[13].max(deepest);
            let build = built + after.elapsed().as_secs_f64() * 1e6;
            for (s, x) in s.iter_mut().zip([1., cost.steps as f64, cost.searches as f64, p.spots.len() as f64, p.pairs.len() as f64, cost.change, search, arm_search, build, ordered, cost.assembly, cost.factor, cost.rest]) {
                *s += x;
            }
            if every() == 1. {
                let mut worst: Vec<usize> = (0..p.spots.len()).collect();
                worst.sort_by(|&a, &b| p.spots[a].gap.total_cmp(&p.spots[b].gap));
                for &i in worst.iter().take(3) {
                    let c = p.pairs.iter().find(|c| c.spots.contains(&i)).unwrap();
                    eprintln!("  nodes {:?} arm {} gap {:.4} n {:.2?} impulse {:.1?}", c.nodes, arm, p.spots[i].gap, p.spots[i].normal, p.spots[i].impulse);
                }
                let fast = (0..arm).max_by(|&a, &b| bodies[members[a]].velocity.norm().total_cmp(&bodies[members[b]].velocity.norm())).unwrap();
                eprintln!("  fastest node {fast}: {:.1?} spin {:.2?} | arm {:.3?}", bodies[members[fast]].velocity.as_slice(), bodies[members[fast]].spin.as_slice(), u[arm]);
            }
            if s[0] == every() {
                let m: Vec<f64> = s.iter().map(|x| x / s[0]).collect();
                eprintln!("SOFT steps {:.1} searches {:.1} points {:.0} pairs {:.0} blocks {} last change {:.3} mm/s | us: search {:.0} arm {:.0} build {:.0} order {:.0} assembly {:.0} factor {:.0} rest {:.0} | deepest {:.0} um",
                    m[1], m[2], m[3], m[4], order.blocks(), m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], s[13]);
                s.fill(0.);
            }
        });
    }
}
