//! The group of pieces that the arm touches, solved by Newton steps with a sparse factorisation (src/newton.rs) instead
//! of sweeps. Only for groups of at least LEGOPHYS_NEWTON rows (unset: never), where sweeps are far from converged.
use super::*;
use crate::newton::{Inside, Law, Options, Problem, Row, Six, Symbolic};
use rapier3d::na::Matrix6;

fn setting(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Settings {
    rows: usize,
    stiff: f64,
    passes: usize,
    settled: f64,
    /// Ordinary sweeps of everything afterwards, instead of those of the other groups.
    sweeps: usize,
    dump: Option<String>,
}

pub(crate) fn sweeps_after() -> usize {
    settings().sweeps
}

fn settings() -> &'static Settings {
    static S: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    S.get_or_init(|| Settings {
        rows: setting("LEGOPHYS_NEWTON", 0.) as usize,
        stiff: setting("LEGOPHYS_NEWTON_STIFF", 10.),
        passes: setting("LEGOPHYS_NEWTON_PASSES", 1.) as usize,
        settled: setting("LEGOPHYS_NEWTON_SETTLED", 0.1),
        sweeps: setting("LEGOPHYS_NEWTON_SWEEPS", 0.) as usize,
        dump: std::env::var("LEGOPHYS_NEWTON_DUMP").ok(),
    })
}

fn setting_once() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| setting("LEGOPHYS_NEWTON_INSIDE", 0.) as usize)
}

fn six(m: &Matrix6<f64>) -> Six {
    std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)]))
}

fn frame(n: &V) -> [V; 3] {
    let t = if n.x.abs() < 0.9 { n.cross(&V::x()) } else { n.cross(&V::y()) }.normalize();
    [*n, t, n.cross(&t)]
}

/// Speeds along the frame of a point `r` from a body's centre.
fn point(frame: &[V; 3], r: &V, sign: f64) -> [[f64; 6]; 3] {
    frame.map(|f| {
        let t = r.cross(&f) * sign;
        [sign * f.x, sign * f.y, sign * f.z, t.x, t.y, t.z]
    })
}

fn row(ends: [Option<(usize, [[f64; 6]; 3])>; 2], bias: f64, mu: f64, law: Law, impulse: [f64; 3]) -> Row {
    let mut there = ends.into_iter().flatten();
    let (node, map) = there.next().unwrap();
    let mut r = Row { node: [node; 2], nodes: 1, map: [map, [[0.; 6]; 3]], bias, mu, law, impulse };
    if let Some((node, map)) = there.next() {
        r.node[1] = node;
        r.map[1] = map;
        r.nodes = 2;
    }
    r
}

/// Solve the arm's group, if it is large enough: speeds, impulses of its contacts, of the arm and of its rolling rows.
/// Returns which contacts and which rolling rows it held; the others are left to the sweeps.
pub(crate) fn solve(bodies: &mut [Body], contacts: &mut [Contact], rolling: &mut [crate::rolling::Row], robot: &mut arm::coupled::Robot) -> Option<(Vec<bool>, Vec<bool>)> {
    let o = settings();
    if o.rows == 0 || contacts.len() < o.rows {
        return None;
    }
    let n = bodies.len();
    let fixed: Vec<bool> = bodies.iter().map(|b| b.inverse_mass == 0.).collect();
    let (dq, inverse, touches) = robot.direct();
    let mut inside = vec![false; n];
    touches.iter().filter(|t| !fixed[t.body]).for_each(|t| inside[t.body] = true);
    if !inside.contains(&true) {
        return None;
    }
    loop {
        let mut grew = false;
        for c in contacts.iter() {
            let [a, b] = c.pair;
            if !fixed[a] && !fixed[b] && inside[a] != inside[b] {
                inside[a] = true;
                inside[b] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mine: Vec<bool> = contacts.iter().map(|c| c.pair.iter().any(|&b| inside[b])).collect();
    if mine.iter().filter(|m| **m).count() < o.rows {
        return None;
    }
    let mut node = vec![usize::MAX; n];
    let mut p = Problem { inverse: Vec::new(), mass: Vec::new(), free: Vec::new(), rows: Vec::new() };
    let members: Vec<usize> = (0..n).filter(|&b| inside[b]).collect();
    for (k, &b) in members.iter().enumerate() {
        node[b] = k;
        let x = &bodies[b];
        let mut m = Matrix6::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&(M::identity() * x.inverse_mass));
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&x.inverse_inertia);
        p.inverse.push(six(&m));
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&(M::identity() / x.inverse_mass));
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&x.inverse_inertia.try_inverse()?);
        p.mass.push(six(&m));
        p.free.push([x.velocity.x, x.velocity.y, x.velocity.z, x.spin.x, x.spin.y, x.spin.z]);
    }
    let joints = members.len();
    p.inverse.push(six(&inverse));
    p.mass.push(six(&inverse.try_inverse()?));
    p.free.push(dq.into());
    let end = |b: usize, map: [[f64; 6]; 3]| (node[b] != usize::MAX).then_some((node[b], map));
    // The arm's rows first: their impulses are in the speeds already.
    let mut places = Vec::new();
    for t in &touches {
        let f = frame(&t.normal);
        let along = |j: &arm::dynamics::Jacobian| -> [[f64; 6]; 3] { f.map(|f| (-(j.transpose() * f)).into()) };
        let of = p.rows.len();
        p.rows.push(row([end(t.body, point(&f, &t.arm, 1.)), Some((joints, along(&t.jac)))], t.approach, t.mu, Law::Contact, f.map(|f| f.dot(&t.impulse))));
        if let Some(length) = t.turns {
            let turn = f.map(|f| [0., 0., 0., f.x, f.y, f.z]);
            p.rows.push(row([end(t.body, turn), Some((joints, along(&t.angular)))], 0., length, Law::Torsion { of }, f.map(|f| f.dot(&t.torque))));
        }
        places.push(of);
    }
    let own: Vec<[f64; 3]> = p.rows.iter().map(|r| r.impulse).collect();
    let with = p.result(&own);
    for (free, with) in p.free.iter_mut().zip(&with) {
        *free = std::array::from_fn(|k| 2. * free[k] - with[k]);
    }
    let first_contact = p.rows.len();
    for (c, _) in contacts.iter_mut().zip(&mine).filter(|(_, m)| **m) {
        if let Some(w) = c.warm.take() {
            c.impulse = w;
        }
        let f = frame(&c.normal);
        let [a, b] = c.pair;
        p.rows.push(row([end(a, point(&f, &c.arms[0], -1.)), end(b, point(&f, &c.arms[1], 1.))], c.bias, if c.bias > 0. { 0. } else { c.friction }, Law::Contact, f.map(|f| f.dot(&c.impulse))));
    }
    let first_rolling = p.rows.len();
    let rolls: Vec<bool> = rolling.iter().map(|r| r.pair.iter().any(|&b| inside[b])).collect();
    for (r, _) in rolling.iter().zip(&rolls).filter(|(_, m)| **m) {
        let f = frame(&r.normal);
        let turn = |sign: f64| [V::zeros(), f[1], f[2]].map(|f| [0., 0., 0., sign * f.x, sign * f.y, sign * f.z]);
        p.rows.push(row([end(r.pair[0], turn(-1.)), end(r.pair[1], turn(1.))], 0., r.bound, Law::Rolling, f.map(|f| f.dot(&r.impulse))));
    }
    if let Some(folder) = &o.dump {
        dump(&p, folder);
    }
    let options = Options { stiff: o.stiff, steps: 30, settled: o.settled, passes: o.passes, freeze: false, heavy: 0., give: setting("LEGOPHYS_NEWTON_GIVE", 0.) };
    let order = Symbolic::new(p.free.len(), &p.joined());
    let inside_steps = setting_once();
    let impulses = if inside_steps > 0 {
        let start = Inside { steps: inside_steps, gap: o.settled * 1e-2, start: 1., speed: 10. };
        let (impulses, _, gap) = p.interior(&start, &order);
        crate::narrow_profile::direct(gap.is_finite());
        if !gap.is_finite() {
            return None;
        }
        impulses
    } else {
        p.answer(&options, &order)?
    };
    let mut impulses_in = Vec::new();
    if o.sweeps > 0 {
        // Sweeps follow, and they put the pile's impulses in first.
        impulses_in = impulses.clone();
        impulses_in[first_contact..first_rolling].iter_mut().for_each(|x| *x = [0.; 3]);
    }
    let u = p.result(if o.sweeps > 0 { &impulses_in } else { &impulses });
    if !u.iter().flatten().all(|x| x.is_finite()) {
        return None;
    }
    let world = |n: &V, x: &[f64; 3]| {
        let f = frame(n);
        f[0] * x[0] + f[1] * x[1] + f[2] * x[2]
    };
    for (&b, u) in members.iter().zip(&u) {
        bodies[b].velocity = V::new(u[0], u[1], u[2]);
        bodies[b].spin = V::new(u[3], u[4], u[5]);
    }
    robot.take_direct(u[joints].into(), touches.iter().zip(&places).map(|(t, &i)| (world(&t.normal, &impulses[i]), if t.turns.is_some() { world(&t.normal, &impulses[i + 1]) } else { V::zeros() })));
    let mut next = impulses[first_contact..first_rolling].iter();
    for (c, _) in contacts.iter_mut().zip(&mine).filter(|(_, m)| **m) {
        c.impulse = world(&c.normal, next.next().unwrap());
    }
    let mut next = impulses[first_rolling..].iter();
    for (r, _) in rolling.iter_mut().zip(&rolls).filter(|(_, m)| **m) {
        r.impulse = world(&r.normal, next.next().unwrap());
    }
    Some((mine, rolls))
}

/// For bench/newton: one text file per problem.
fn dump(p: &Problem, folder: &str) {
    use std::fmt::Write;
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut s = format!("{} {}\n", p.free.len(), p.rows.len());
    let mut line = |x: &mut dyn Iterator<Item = f64>| {
        x.for_each(|v| write!(s, "{v:e} ").unwrap());
        s.push('\n');
    };
    for i in 0..p.free.len() {
        line(&mut p.free[i].iter().chain(p.inverse[i].iter().flatten()).chain(p.mass[i].iter().flatten()).copied());
    }
    for r in &p.rows {
        let law = match r.law { Law::Contact => -1., Law::Rolling => -2., Law::Torsion { of } => of as f64 };
        line(&mut [r.node[0] as f64, r.node[1] as f64, r.nodes as f64, r.bias, r.mu, law].into_iter().chain(r.impulse).chain(r.map.iter().flatten().flatten().copied()));
    }
    let k = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = std::fs::write(format!("{folder}/{}-{k:05}.txt", std::env::var("LEGOPHYS_NEWTON_DUMP_NAME").unwrap_or_default()), s);
}
