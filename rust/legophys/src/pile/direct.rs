//! The group of pieces that the arm touches, solved by interior point steps with a sparse factorisation (src/newton.rs)
//! where sweeps do not settle it. Only for groups of at least LEGOPHYS_NEWTON rows (unset: never).
use super::*;
use crate::newton::{Law, Options, Problem, Row, Shape, Six, Symbolic};
use rapier3d::na::Matrix6;

struct Settings {
    rows: usize,
    /// Sweeps before, steps, and sweeps after.
    first: usize,
    steps: usize,
    sweeps: usize,
    settled: f64,
    /// Sweeps before while the arm presses already, and substeps then (0: as usual).
    again: usize,
    substeps: usize,
}

fn settings() -> &'static Settings {
    static S: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    let setting = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    S.get_or_init(|| Settings {
        rows: setting("LEGOPHYS_NEWTON", 0.) as usize,
        first: setting("LEGOPHYS_NEWTON_FIRST", 24.) as usize,
        steps: setting("LEGOPHYS_NEWTON_STEPS", 15.) as usize,
        sweeps: setting("LEGOPHYS_NEWTON_SWEEPS", 16.) as usize,
        settled: setting("LEGOPHYS_NEWTON_SETTLED", 1e-3),
        again: setting("LEGOPHYS_NEWTON_AGAIN", 24.) as usize,
        substeps: setting("LEGOPHYS_NEWTON_SUBSTEPS", 0.) as usize,
    })
}

/// Ticks for which the arm counts as pressing after a direct solve.
const PRESSING: u32 = 5;

/// Substeps of this tick: LEGOPHYS_NEWTON_SUBSTEPS while the arm presses on a large group, if set.
pub(crate) fn substeps(usual: usize) -> usize {
    let o = settings();
    if o.rows == 0 {
        return usual;
    }
    rest::with_pressing(|p| {
        let pressing = *p > 0;
        *p = p.saturating_sub(1);
        if pressing && o.substeps > 0 { o.substeps } else { usual }
    })
}

fn six(m: &Matrix6<f64>) -> Six {
    std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)]))
}

fn frame(n: &V) -> [[f64; 3]; 3] {
    let t = if n.x.abs() < 0.9 { n.cross(&V::x()) } else { n.cross(&V::y()) }.normalize();
    [*n, t, n.cross(&t)].map(Into::into)
}

/// A vector along the frame of its row, and back.
fn along(n: &V, x: &V) -> [f64; 3] {
    frame(n).map(|f| V::from(f).dot(x))
}
fn world(n: &V, x: &[f64; 3]) -> V {
    let f = frame(n).map(V::from);
    f[0] * x[0] + f[1] * x[1] + f[2] * x[2]
}

/// The rows around the arm swept with everything else (LEGOPHYS_GRIP_SWEEPS, LEGOPHYS_GRIP_LOCAL); the last change.
pub(crate) fn sweep(bodies: &mut [Body], contacts: &mut [Contact], rolling: &mut [crate::rolling::Row], r: &mut arm::coupled::Robot, limit: usize, tolerance: f64) -> f64 {
    use crate::fast_rows::{Ask, Local};
    // LEGOPHYS_GRIP_SWEEPS=N: the arm's own contacts are swept N times per sweep of the pile. A gram held
    // between heavy jaws converges slowly; stopped early, the grip force jumps from tick to tick and the
    // piece creeps out. Only these few rows need it.
    let grip_sweeps = crate::env_flag_usize("LEGOPHYS_GRIP_SWEEPS").unwrap_or(1).max(1);
    let ask = std::cell::Cell::new(Ask::All);
    let arm_impulses = std::cell::RefCell::new(Vec::new());
    let rounds = crate::env_flag_usize("LEGOPHYS_GRIP_LOCAL").unwrap_or(1);
    let mut touched = Vec::new();
    if rounds > 1 {
        touched = vec![false; bodies.len()];
        r.mark_dynamic_contacts(&mut touched);
    }
    let local = touched.contains(&true).then(|| Local { touched: &touched, ask: &ask, arm: &arm_impulses, rounds, settled: grip_settled() });
    crate::solve_around(bodies, contacts, limit, tolerance, true, |b, c| {
        match ask.get() {
            Ask::All => {}
            Ask::Add => {
                r.nudge(&arm_impulses.borrow(), b);
                return 0.;
            }
            what => {
                let change = if what == Ask::Arm { r.sweep(b) } else { 0. };
                r.impulses(&mut arm_impulses.borrow_mut());
                return change;
            }
        }
        let mut largest = if rolling.is_empty() { 0. } else { crate::rolling::sweep(rolling, b, c) };
        for _ in 0..grip_sweeps {
            let change = r.sweep(b);
            largest = largest.max(change);
            if change <= 1e-12 {
                break;
            }
        }
        largest
    }, local)
}

/// Solve everything: by sweeps, unless the arm's group is large and a first few sweeps do not settle it. Then that
/// group is solved directly from where they came to, and a few more sweeps set each contact right.
pub(crate) fn solve_all(bodies: &mut [Body], contacts: &mut [Contact], rolling: &mut [crate::rolling::Row], robot: &mut arm::coupled::Robot, limit: usize, tolerance: f64) {
    let o = settings();
    let Some(inside) = group(bodies, contacts, robot) else {
        sweep(bodies, contacts, rolling, robot, limit, tolerance);
        return;
    };
    let parts = |x: &[[usize; 2]]| -> Vec<bool> { x.iter().map(|p| p.iter().any(|&b| inside[b])).collect() };
    let mine = parts(&contacts.iter().map(|c| c.pair).collect::<Vec<_>>());
    let rolls = parts(&rolling.iter().map(|r| r.pair).collect::<Vec<_>>());
    let pick = |want: bool| -> Vec<Contact> { contacts.iter().zip(&mine).filter(|(_, m)| **m == want).map(|(c, _)| c.clone()).collect() };
    let pick_rolls = |want: bool| -> Vec<crate::rolling::Row> { rolling.iter().zip(&rolls).filter(|(_, m)| **m == want).map(|(r, _)| r.clone()).collect() };
    let (mut held, mut others) = (pick(true), pick(false));
    let (mut held_rolls, mut other_rolls) = (pick_rolls(true), pick_rolls(false));
    // Every call takes the mask of what the sticking solver must leave alone.
    let mask = crate::STICK_EXCLUDE.with(|e| e.borrow().clone());
    let masked = || crate::STICK_EXCLUDE.with(|e| *e.borrow_mut() = mask.clone());
    if !others.is_empty() {
        crate::solve_around(bodies, &mut others, limit, tolerance, true, |b, c| crate::rolling::sweep(&mut other_rolls, b, c), None);
    }
    masked();
    let first = if rest::with_pressing(|p| *p) > 0 { o.again } else { o.first }.min(limit);
    let change = sweep(bodies, &mut held, &mut held_rolls, robot, first, tolerance);
    if change > tolerance {
        rest::with_pressing(|p| *p = PRESSING);
        let solved = solve(bodies, &mut held, &mut held_rolls, robot).is_some();
        // The speeds are without the contacts' impulses now, which a solve puts in itself.
        masked();
        sweep(bodies, &mut held, &mut held_rolls, robot, if solved { o.sweeps } else { limit.saturating_sub(first).max(1) }, tolerance);
    }
    let (mut held, mut others) = (held.into_iter(), others.into_iter());
    contacts.iter_mut().zip(&mine).for_each(|(c, m)| *c = if *m { held.next() } else { others.next() }.unwrap());
    let (mut held, mut others) = (held_rolls.into_iter(), other_rolls.into_iter());
    rolling.iter_mut().zip(&rolls).for_each(|(r, m)| *r = if *m { held.next() } else { others.next() }.unwrap());
}

/// The bodies that contacts join with the arm, if these contacts are enough for a direct solve.
fn group(bodies: &[Body], contacts: &[Contact], robot: &arm::coupled::Robot) -> Option<Vec<bool>> {
    let o = settings();
    if o.rows == 0 || contacts.len() < o.rows {
        return None;
    }
    let fixed: Vec<bool> = bodies.iter().map(|b| b.inverse_mass == 0.).collect();
    let mut inside = vec![false; bodies.len()];
    robot.mark_dynamic_contacts(&mut inside);
    if !inside.contains(&true) {
        return None;
    }
    loop {
        let mut grew = false;
        for c in contacts {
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
    (contacts.iter().filter(|c| c.pair.iter().any(|&b| inside[b])).count() >= o.rows).then_some(inside)
}

/// Solve one group with the arm directly, from speeds that all impulses are part of. Leaves the speeds without the
/// contacts' impulses, also where it gives up (None).
fn solve(bodies: &mut [Body], contacts: &mut [Contact], rolling: &mut [crate::rolling::Row], robot: &mut arm::coupled::Robot) -> Option<()> {
    let o = settings();
    let n = bodies.len();
    let (dq, inverse, touches) = robot.direct();
    let mut inside = vec![false; n];
    contacts.iter().flat_map(|c| c.pair).for_each(|b| inside[b] = bodies[b].inverse_mass != 0.);
    for c in contacts.iter() {
        c.apply(bodies, -c.impulse);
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
    // The arm's rows first; then the rolling ones, then the contacts.
    let mut places = Vec::new();
    for t in &touches {
        let f = frame(&t.normal);
        let joint = |j: &arm::dynamics::Jacobian| -> [[f64; 6]; 3] { f.map(|f| (-(j.transpose() * V::from(f))).into()) };
        let of = p.rows.len();
        let point = Shape::Point { frame: f, arms: [[0.; 3], t.arm.into()] };
        let map = Shape::Map(Box::new([point.weights(1), joint(&t.jac)]));
        p.rows.push(Row { node: [node[t.body], joints], shape: map, bias: t.approach, mu: t.mu, law: Law::Contact, impulse: along(&t.normal, &t.impulse) });
        if let Some(length) = t.turns {
            let map = Shape::Map(Box::new([Shape::Turn { frame: f }.weights(1), joint(&t.angular)]));
            p.rows.push(Row { node: [node[t.body], joints], shape: map, bias: 0., mu: length, law: Law::Torsion { of }, impulse: along(&t.normal, &t.torque) });
        }
        places.push(of);
    }
    let first_rolling = p.rows.len();
    for r in rolling.iter() {
        p.rows.push(Row { node: r.pair.map(|b| node[b]), shape: Shape::Turn { frame: frame(&r.normal) }, bias: 0., mu: r.bound, law: Law::Rolling, impulse: along(&r.normal, &r.impulse) });
    }
    // What these put into the speeds comes out again.
    let with = p.result(p.rows.iter().map(|r| r.impulse));
    for (free, with) in p.free.iter_mut().zip(&with) {
        *free = std::array::from_fn(|k| 2. * free[k] - with[k]);
    }
    let first_contact = p.rows.len();
    for c in contacts.iter() {
        let shape = Shape::Point { frame: frame(&c.normal), arms: c.arms.map(Into::into) };
        p.rows.push(Row { node: c.pair.map(|b| node[b]), shape, bias: c.bias, mu: if c.bias > 0. { 0. } else { c.friction }, law: Law::Contact, impulse: along(&c.normal, &c.impulse) });
    }
    let order = order(p.free.len(), p.joined());
    let found = p.solve(&Options { steps: o.steps, gap: o.settled, start: 1., speed: 10. }, &order).filter(|x| x.iter().flatten().all(|x| x.is_finite()));
    crate::narrow_profile::direct(found.is_some());
    let impulses = found?;
    let u = p.result(impulses.iter().enumerate().map(|(i, x)| if i < first_contact { *x } else { [0.; 3] }));
    for (&b, u) in members.iter().zip(&u) {
        bodies[b].velocity = V::new(u[0], u[1], u[2]);
        bodies[b].spin = V::new(u[3], u[4], u[5]);
    }
    robot.take_direct(u[joints].into(), touches.iter().zip(&places).map(|(t, &i)| (world(&t.normal, &impulses[i]), if t.turns.is_some() { world(&t.normal, &impulses[i + 1]) } else { V::zeros() })));
    rolling.iter_mut().zip(&impulses[first_rolling..]).for_each(|(r, x)| r.impulse = world(&r.normal, x));
    contacts.iter_mut().zip(&impulses[first_contact..]).for_each(|(c, x)| c.impulse = world(&c.normal, x));
    Some(())
}

/// The order of elimination; that of the last solve if the same bodies touch.
pub(super) fn order(nodes: usize, joined: Vec<(usize, usize)>) -> std::rc::Rc<Symbolic> {
    type Known = Option<(usize, Vec<(usize, usize)>, std::rc::Rc<Symbolic>)>;
    thread_local! { static LAST: std::cell::RefCell<Known> = const { std::cell::RefCell::new(None) }; }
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

