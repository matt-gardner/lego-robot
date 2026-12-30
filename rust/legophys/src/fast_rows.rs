//! The sweeps of `solve_with` with everything that stays constant during a solve worked out beforehand (opt-in,
//! LEGOPHYS_FAST_ROWS=1).
//!
//! Same rows, same order, same laws as the loop in `solve_with`; results differ by rounding only. A row is kept in its
//! own directions (normal, two tangents): how the speeds of its two bodies add up along each, and what an impulse along
//! each does to them. An update is then a few dot products instead of cross products and matrix products.
use crate::{Body, Contact, M, V};

pub(crate) fn on() -> bool {
    crate::env_flag!("LEGOPHYS_FAST_ROWS")
}

/// Two tangents side by side.
type Two = [f64; 2];

/// Speeds of a body: velocity and spin.
#[derive(Clone, Copy, PartialEq)]
struct Speed {
    v: [f64; 3],
    w: [f64; 3],
}

/// Rounds without progress after which a call gives up. On a pinched block of 0.1 to 5 g, 8 lost some pieces that
/// friction holds easily and 12 none.
const STUCK: usize = 16;

/// A row with everything an update needs, in its own directions: the normal, and two tangents side by side.
struct Row {
    normal: [f64; 3],
    /// Per body: weights of its spin in the speed along the normal. Signs are those of body 1 against body 0.
    turn: [[f64; 3]; 2],
    bias: f64,
    inverse_normal: f64,
    /// Impulse along the normal, and along the tangents.
    load: f64,
    along: Two,
    /// 0 for a row that is not touching yet: it has no friction.
    friction: f64,
    inverse_mass: [f64; 2],
    pair: [u32; 2],
    fixed: [bool; 2],
    /// Which contact this is.
    contact: u32,
    tangents: [Two; 3],
    turn_tangents: [[Two; 3]; 2],
    /// Speed along the tangents per unit normal impulse, and along the second per unit of the first.
    cross: Two,
    second: f64,
    /// Tangential effective masses, inverted; 0 where there is none.
    inverse_tangent: Two,
    /// Per body: change of its spin per unit impulse along the normal and the tangents.
    spin: [[f64; 3]; 2],
    spin_tangents: [[Two; 3]; 2],
}

#[inline(always)]
fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

#[inline(always)]
fn dots(a: &[Two; 3], b: &[f64; 3]) -> Two {
    std::array::from_fn(|k| a[2][k].mul_add(b[2], a[1][k].mul_add(b[1], a[0][k] * b[0])))
}

/// Repeated sweeps around the arm (LEGOPHYS_GRIP_LOCAL=N): after each sweep of all rows, the arm's own rows and every
/// row of the bodies it touches are swept again, up to N - 1 times. A light piece between heavy jaws converges slowly
/// and needs it; its contacts with the table and its neighbours must take part, or a push is solved against contacts
/// that stand still. The rounds carry momentum (nonsmooth nonlinear conjugate gradient, as in the sticking pass): each
/// starts a step further along the way the last ones went, which takes far fewer rounds than repeating alone.
pub(crate) struct Local<'a> {
    pub touched: &'a [bool],
    /// What `extra` is asked to do.
    pub ask: &'a std::cell::Cell<Ask>,
    /// Impulses of the arm's rows, as `extra` leaves them after a round, or what it shall add.
    pub arm: &'a std::cell::RefCell<Vec<V>>,
    pub rounds: usize,
    /// No further round once one changes no impulse by more than this.
    pub settled: f64,
    /// Bodies of the groups the arm touches, for momentum over the sweeps (LEGOPHYS_GRIP_WIDE, `wide`).
    pub group: Option<&'a [bool]>,
    /// Whether the arm holds a piece between two of its contacts: then rounds follow each sweep there as well.
    pub pinched: bool,
    pub kept: &'a std::cell::RefCell<Kept>,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Ask {
    /// The usual sweep of everything that is not a contact row.
    All,
    /// Sweep the arm's rows only and report their impulses.
    Arm,
    /// Report them.
    Report,
    /// Add to them.
    Add,
    /// Report everything of the arm's groups that `extra` keeps: impulses, then the joint speeds in the last two entries.
    State,
    /// Take such a state over. The speeds of the bodies are the caller's.
    Take,
}

/// Momentum over the rounds of one call.
#[derive(Default)]
struct Momentum {
    /// Impulses the last round started from, and the direction, for the arm's rows and then the contact rows.
    from: Vec<V>,
    along: Vec<V>,
    size: f64,
}

impl Momentum {
    /// Take note of where a round ended; returns the share of the direction that is kept: with 0 there is nothing to add.
    /// `lost` is told which rows drop out of the direction, and what they would have added.
    fn after(&mut self, now: &[V], mut lost: impl FnMut(usize, V)) -> f64 {
        let size: f64 = now.iter().zip(&self.from).map(|(a, b)| (a - b).norm_squared()).sum();
        let share = if self.size > 0. { size / self.size } else { 0. };
        self.size = size;
        let keep = if share > 1. { 0. } else { share };
        for (i, ((p, a), b)) in self.along.iter_mut().zip(now).zip(&self.from).enumerate() {
            // A row that did not move has no way to follow.
            if a == b {
                if keep > 0. && *p != V::zeros() {
                    lost(i, *p * keep);
                }
                *p = V::zeros();
            } else {
                *p *= keep;
            }
        }
        keep
    }
    /// The direction includes the round just noted from now on.
    fn include(&mut self, now: &[V]) {
        for ((p, a), b) in self.along.iter_mut().zip(now).zip(&mut self.from) {
            let step = a - *b;
            *b = a + *p;
            *p += step;
        }
    }
}

impl Row {
    fn new(b: &[Body], c: &Contact, contact: usize, factors: &(M, f64, (V, V, [f64; 3]), V), fixed: &[bool]) -> Row {
        let (k, inverse_normal, (t1, t2, inv), kn) = factors;
        let turn = |i: usize, x: &V| c.arms[i].cross(x) * if i == 0 { -1. } else { 1. };
        let spin = |i: usize, x: &V| b[c.pair[i]].inverse_inertia * turn(i, x);
        let side = |x: V, y: V| -> [Two; 3] { std::array::from_fn(|k| [x[k], y[k]]) };
        let inverse = |x: f64| if x > 0. { 1. / x } else { 0. };
        Row {
            normal: c.normal.into(),
            turn: [0, 1].map(|i| turn(i, &c.normal).into()),
            bias: c.bias,
            inverse_normal: *inverse_normal,
            load: c.normal.dot(&c.impulse),
            along: [t1.dot(&c.impulse), t2.dot(&c.impulse)],
            friction: if c.bias > 0. { 0. } else { c.friction },
            inverse_mass: c.pair.map(|i| b[i].inverse_mass),
            pair: c.pair.map(|i| i as u32),
            fixed: c.pair.map(|i| fixed[i]),
            contact: contact as u32,
            tangents: side(*t1, *t2),
            turn_tangents: [0, 1].map(|i| side(turn(i, t1), turn(i, t2))),
            cross: [t1.dot(kn), t2.dot(kn)],
            second: t2.dot(&(k * t1)),
            inverse_tangent: [inverse(inv[0]), inverse(inv[2])],
            spin: [0, 1].map(|i| spin(i, &c.normal).into()),
            spin_tangents: [0, 1].map(|i| side(spin(i, t1), spin(i, t2))),
        }
    }

    /// The same contact in a later substep.
    fn renew(&mut self, c: &Contact) {
        let t = &self.tangents;
        self.load = dot(&self.normal, &c.impulse.into());
        self.along = std::array::from_fn(|k| t[0][k] * c.impulse.x + t[1][k] * c.impulse.y + t[2][k] * c.impulse.z);
        self.bias = c.bias;
        self.friction = if c.bias > 0. { 0. } else { c.friction };
    }

    /// The impulse in space.
    fn impulse(&self) -> V {
        let t = &self.tangents;
        V::from_fn(|k, _| self.normal[k] * self.load + t[k][0] * self.along[0] + t[k][1] * self.along[1])
    }

    fn state(&self) -> [f64; 3] {
        [self.load, self.along[0], self.along[1]]
    }

    /// Change the speeds as an impulse along the directions does.
    #[inline(always)]
    fn push(&self, by: f64, along: Two, u: &mut [Speed]) {
        let t = &self.tangents;
        let linear: [f64; 3] = std::array::from_fn(|k| t[k][1].mul_add(along[1], t[k][0].mul_add(along[0], self.normal[k] * by)));
        for (i, sign) in [(0, -1.), (1, 1.)] {
            if self.fixed[i] {
                continue;
            }
            let u = &mut u[self.pair[i] as usize];
            let (n, t, share) = (&self.spin[i], &self.spin_tangents[i], self.inverse_mass[i] * sign);
            for k in 0..3 {
                u.v[k] = share.mul_add(linear[k], u.v[k]);
                u.w[k] = t[k][1].mul_add(along[1], t[k][0].mul_add(along[0], n[k].mul_add(by, u.w[k])));
            }
        }
    }

    /// Add to the impulse without applying the laws: an update must follow. The speeds are changed by the caller.
    fn nudge(&mut self, by: &V) {
        self.load += by.x;
        self.along = [self.along[0] + by.y, self.along[1] + by.z];
    }

    /// One update; returns the squared impulse change.
    #[inline(always)]
    fn update(&mut self, u: &mut [Speed]) -> f64 {
        let [a, d] = self.pair.map(|i| i as usize);
        let (ua, ud) = (u[a], u[d]);
        let v: [f64; 3] = std::array::from_fn(|k| ud.v[k] - ua.v[k]);
        let speed = dot(&self.normal, &v) + (dot(&self.turn[0], &ua.w) + dot(&self.turn[1], &ud.w));
        let load = (self.load - (speed + self.bias) * self.inverse_normal).max(0.);
        let by = load - self.load;
        let next = if load == 0. {
            // The usual case of a row that carries nothing and still does not.
            if by == 0. && self.along == [0.; 2] {
                return 0.;
            }
            [0.; 2]
        } else {
            let (s, sa, sd) = (dots(&self.tangents, &v), dots(&self.turn_tangents[0], &ua.w), dots(&self.turn_tangents[1], &ud.w));
            let s: Two = std::array::from_fn(|k| self.cross[k].mul_add(by, s[k] + (sa[k] + sd[k])));
            let d1 = -s[0] * self.inverse_tangent[0];
            let d2 = -self.second.mul_add(d1, s[1]) * self.inverse_tangent[1];
            let (x, y) = (self.along[0] + d1, self.along[1] + d2);
            let radius = self.friction * load;
            let size = x.mul_add(x, y * y);
            if size > radius * radius {
                let shrink = radius / size.sqrt();
                [x * shrink, y * shrink]
            } else {
                [x, y]
            }
        };
        let along = [next[0] - self.along[0], next[1] - self.along[1]];
        self.push(by, along, u);
        self.load = load;
        self.along = next;
        by * by + (along[0] * along[0] + along[1] * along[1])
    }
}

impl Speed {
    const ZERO: Speed = Speed { v: [0.; 3], w: [0.; 3] };

    /// `share` times this, plus `by`.
    fn mix(&mut self, share: f64, by: &Speed) {
        for k in 0..3 {
            self.v[k] = self.v[k].mul_add(share, by.v[k]);
            self.w[k] = self.w[k].mul_add(share, by.w[k]);
        }
    }

    fn times(&self, by: f64) -> Speed {
        Speed { v: self.v.map(|x| x * by), w: self.w.map(|x| x * by) }
    }

    fn less(&self, by: &Speed) -> Speed {
        Speed { v: std::array::from_fn(|k| self.v[k] - by.v[k]), w: std::array::from_fn(|k| self.w[k] - by.w[k]) }
    }
}

fn put(x: &mut Body, u: &Speed) {
    x.velocity = u.v.into();
    x.spin = u.w.into();
}

fn take(x: &Body) -> Speed {
    Speed { v: x.velocity.into(), w: x.spin.into() }
}

/// The rows in an order that gives the same result to the last bit, but in which neighbours seldom wait for each other:
/// rows that share a moving body keep their order, and rows that share none stand together.
fn independent(contacts: &[Contact], fixed: &[bool]) -> Vec<u32> {
    let mut reached = vec![0u32; fixed.len()];
    let level: Vec<u32> = contacts
        .iter()
        .map(|c| {
            let moving = || c.pair.into_iter().filter(|&i| !fixed[i]);
            let level = moving().map(|i| reached[i]).max().unwrap_or(0);
            moving().for_each(|i| reached[i] = level + 1);
            level
        })
        .collect();
    let mut order: Vec<u32> = (0..contacts.len() as u32).collect();
    order.sort_by_key(|&i| level[i as usize]);
    order
}

/// The rounds around the arm: its contacts and all contacts of the pieces it touches.
struct Around {
    near: Vec<usize>,
    touched: Vec<usize>,
    /// The moving bodies of the near rows; what the direction of these rows does to their speeds, per body; and their
    /// speeds before a round.
    bodies: Vec<usize>,
    way: Vec<Speed>,
    before: Vec<Speed>,
    going: Momentum,
    now: Vec<V>,
    gone: Vec<(usize, V)>,
}

impl Around {
    fn new(rows: &[Row], fixed: &[bool], l: &Local) -> Around {
        let mut near: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].pair.iter().any(|&k| l.touched[k as usize])).collect();
        near.sort_by_key(|&i| rows[i].contact);
        let mut bodies: Vec<usize> = near.iter().flat_map(|&i| rows[i].pair).map(|i| i as usize).filter(|&i| !fixed[i]).collect();
        bodies.sort_unstable();
        bodies.dedup();
        Around {
            touched: (0..l.touched.len()).filter(|&i| l.touched[i]).collect(),
            way: vec![Speed::ZERO; if near.is_empty() { 0 } else { fixed.len() }],
            before: vec![Speed::ZERO; bodies.len()],
            near,
            bodies,
            going: Momentum::default(),
            now: Vec::new(),
            gone: Vec::new(),
        }
    }

    /// Rounds until they settle, or bring no progress, or reach their number.
    fn settle(&mut self, b: &mut [Body], rows: &mut [Row], u: &mut [Speed], extra: &mut impl FnMut(&mut [Body], &[Contact]) -> f64, l: &Local) {
        let Around { near, touched, bodies, way, before, going, now, gone } = self;
        let mut ask = |what: Ask, b: &mut [Body], u: &mut [Speed]| {
            l.ask.set(what);
            touched.iter().for_each(|&i| put(&mut b[i], &u[i]));
            let change = extra(b, &[]);
            touched.iter().for_each(|&i| u[i] = take(&b[i]));
            change
        };
        let gather = |rows: &[Row], now: &mut Vec<V>| {
            now.clear();
            now.extend_from_slice(&l.arm.borrow());
            now.extend(near.iter().map(|&i| V::new(rows[i].load, rows[i].along[0], rows[i].along[1])));
        };
        ask(Ask::Report, b, u);
        gather(rows, &mut going.from);
        going.along.clear();
        going.along.resize(going.from.len(), V::zeros());
        going.size = 0.;
        bodies.iter().for_each(|&i| way[i] = Speed::ZERO);
        let (mut best, mut since) = (f64::INFINITY, 0);
        for round in 1..l.rounds {
            let mut change = ask(Ask::Arm, b, u);
            before.iter_mut().zip(bodies.iter()).for_each(|(x, &i)| *x = u[i]);
            for &i in near.iter() {
                change = change.max(rows[i].update(u));
            }
            // Between two laws (stick or slip) the rounds can go in circles; more of them would not help.
            since = if change < 0.5 * best { 0 } else { since + 1 };
            best = best.min(change);
            if change <= l.settled * l.settled || since == STUCK || round + 1 == l.rounds {
                break;
            }
            gather(rows, now);
            let arm = now.len() - near.len();
            // Speeds follow impulses linearly: what this round did to them is what its steps do.
            before.iter_mut().zip(bodies.iter()).for_each(|(x, &i)| *x = u[i].less(x));
            let keep = going.after(now, |i, by| {
                if i >= arm {
                    gone.push((i - arm, by));
                }
            });
            bodies.iter().for_each(|&i| way[i].mix(keep, &Speed::ZERO));
            for (i, by) in gone.drain(..) {
                rows[near[i]].push(-by.x, [-by.y, -by.z], way);
            }
            if keep > 0. {
                l.arm.borrow_mut().copy_from_slice(&going.along[..arm]);
                ask(Ask::Add, b, u);
                for (&i, by) in near.iter().zip(&going.along[arm..]) {
                    rows[i].nudge(by);
                }
                bodies.iter().for_each(|&i| u[i].mix(1., &way[i]));
            }
            before.iter().zip(bodies.iter()).for_each(|(x, &i)| way[i].mix(1., x));
            going.include(now);
        }
        l.ask.set(Ask::All);
    }
}

/// The last sweeps of `wide` go without momentum, so that what is left of it settles.
const CALM: usize = 3;
/// Largest share of the last step that is taken once more. Beyond it, contacts that open and close make it overshoot.
const SHARE: f64 = 0.9;
/// Growth of the largest squared change from one sweep to the next that begins the momentum again.
const GROWN: f64 = 16.;
/// Every so many sweeps all rows are asked, in between only those that touch or carry something.
const LOOK: usize = 4;

/// Sweeps with momentum over the whole groups the arm touches (LEGOPHYS_GRIP_WIDE).
///
/// A hand that presses on a pile loads one group of a hundred pieces. A sweep hands force on from neighbour to
/// neighbour only, so repeated alone they need thousands to carry the load to the table. Here each sweep starts a step
/// further along the way the last one went (Nesterov's scheme, begun again whenever the way turns back), which takes
/// about the square root of that number. Impulses and speeds are moved alike, so they always belong together, and the
/// laws hold after every sweep. Other groups are swept as usual.
fn wide(
    b: &mut [Body],
    contacts: &mut [Contact],
    rows: &mut [Row],
    limit: usize,
    tolerance: f64,
    extra: &mut impl FnMut(&mut [Body], &[Contact]) -> f64,
    l: &Local,
) -> (f64, usize) {
    let group = l.group.unwrap_or(&[]);
    let mut u: Vec<Speed> = b.iter().map(take).collect();
    let moving: Vec<usize> = (0..b.len()).filter(|&i| group[i]).collect();
    let mut around = l.pinched.then(|| Around::new(rows, &b.iter().map(|x| x.inverse_mass == 0. && x.inverse_inertia == M::zeros()).collect::<Vec<_>>(), l));
    let ours: Vec<bool> = rows.iter().map(|r| r.pair.iter().any(|&k| group[k as usize])).collect();
    // Rows that are not touching and carry nothing are half of all; most sweeps leave them out.
    let all: Vec<u32> = (0..rows.len() as u32).collect();
    let mut busy: Vec<u32> = Vec::new();
    // Where the last sweep ended, and where this one started.
    let mut from: Vec<[f64; 3]> = rows.iter().map(Row::state).collect();
    let mut last = from.clone();
    let mut last_speeds: Vec<Speed> = Vec::new();
    let (mut last_arm, mut from_arm): (Vec<V>, Vec<V>) = (Vec::new(), Vec::new());
    let (mut pace, mut residual, mut done) = (1f64, f64::INFINITY, 0);
    let mut before = f64::INFINITY;
    while done < limit {
        let whole = done % LOOK == 0 || done + CALM >= limit;
        let some: &[u32] = if whole { &all } else { &busy };
        done += 1;
        for (x, u) in b.iter_mut().zip(&u) {
            put(x, u);
        }
        if crate::rolling::live() {
            rows.iter().for_each(|r| contacts[r.contact as usize].impulse = r.impulse()); // The rolling rows read the loads.
        }
        residual = extra(b, contacts);
        for (x, u) in b.iter().zip(&mut u) {
            *u = take(x);
        }
        for &i in some {
            residual = residual.max(rows[i as usize].update(&mut u));
        }
        if let Some(around) = &mut around {
            around.settle(b, rows, &mut u, extra, l);
        }
        if done == limit {
            break;
        }
        if residual <= tolerance * tolerance {
            if whole {
                break;
            }
            // Settled for the busy rows: the next sweep asks all of them.
            done = done.next_multiple_of(LOOK).min(limit - 1);
        }
        l.ask.set(Ask::State);
        extra(b, &[]);
        let mut arm = l.arm.borrow_mut();
        let first = last_arm.is_empty();
        if first {
            last_speeds = moving.iter().map(|&i| u[i]).collect();
            last_arm.clone_from(&arm);
            from_arm.clone_from(&arm);
        }
        // Whether this sweep pulled back against the way from the last end to this one.
        let mut back = 0.;
        if !first {
            for i in some.iter().map(|&i| i as usize).filter(|&i| ours[i]) {
                let (now, x, y) = (rows[i].state(), &last[i], &from[i]);
                back += (y[0] - now[0]) * (now[0] - x[0]) + (y[1] - now[1]) * (now[1] - x[1]) + (y[2] - now[2]) * (now[2] - x[2]);
            }
            for ((now, x), y) in arm.iter().zip(&last_arm).zip(&from_arm).take(arm.len() - 2) {
                back += (y - now).dot(&(now - x));
            }
        }
        // So does a sweep that changes much more than the one before: contacts that opened or closed threw it off the way.
        let thrown = residual > GROWN * before;
        before = residual;
        let share = if first || back > 0. || thrown || done + CALM >= limit {
            pace = 1.;
            0.
        } else {
            let next = 0.5 * (1. + (1. + 4. * pace * pace).sqrt());
            let share = ((pace - 1.) / next).min(SHARE);
            pace = next;
            share
        };
        for i in some.iter().map(|&i| i as usize) {
            let (now, x) = (rows[i].state(), last[i]);
            let ahead: [f64; 3] = if ours[i] { std::array::from_fn(|k| share.mul_add(now[k] - x[k], now[k])) } else { now };
            last[i] = now;
            from[i] = ahead;
            rows[i].load = ahead[0];
            rows[i].along = [ahead[1], ahead[2]];
        }
        for (&i, x) in moving.iter().zip(&mut last_speeds) {
            let now = u[i];
            u[i].mix(1. + share, &x.times(-share));
            *x = now;
        }
        for ((now, x), y) in arm.iter_mut().zip(&mut last_arm).zip(&mut from_arm) {
            *y = *now + (*now - *x) * share;
            *x = *now;
            *now = *y;
        }
        drop(arm);
        if share > 0. {
            l.ask.set(Ask::Take);
            extra(b, &[]);
        }
        l.ask.set(Ask::All);
        if whole {
            busy.clear();
            busy.extend(all.iter().copied().filter(|&i| rows[i as usize].bias <= 0. || rows[i as usize].state() != [0.; 3]));
        }
    }
    for (x, u) in b.iter_mut().zip(&u) {
        put(x, u);
    }
    (residual, done)
}

/// Rows worked out for a tick, kept over its substeps: only gaps and impulses change from one to the next.
#[derive(Default)]
pub(crate) struct Kept(Vec<Row>);

impl Kept {
    /// To be called when the contacts are others.
    pub fn clear(&mut self) {
        self.0.clear();
    }
}

/// `solve_with` for contacts of which some hang together with a piece the arm touches: warm start, then `wide`.
pub(crate) fn solve_groups(
    b: &mut [Body],
    contacts: &mut [Contact],
    limit: usize,
    tolerance: f64,
    extra: &mut impl FnMut(&mut [Body], &[Contact]) -> f64,
    l: &Local,
) -> (f64, usize) {
    let mut kept = l.kept.borrow_mut();
    let rows = &mut kept.0;
    if rows.len() == contacts.len() {
        rows.iter_mut().for_each(|r| r.renew(&contacts[r.contact as usize]));
    } else {
        let fixed: Vec<bool> = b.iter().map(|x| x.inverse_mass == 0. && x.inverse_inertia == M::zeros()).collect();
        // Rows that do not touch yet come last: the sweeps that leave them out then read their memory in one go.
        let (touching, apart): (Vec<u32>, Vec<u32>) = independent(contacts, &fixed).into_iter().partition(|&i| contacts[i as usize].bias <= 0.);
        *rows = touching
            .into_iter()
            .chain(apart)
            .map(|i| i as usize)
            .map(|i| Row::new(b, &contacts[i], i, &crate::factor(b, &contacts[i]), &fixed))
            .collect();
    }
    let mut u: Vec<Speed> = b.iter().map(take).collect();
    for r in rows.iter().filter(|r| r.state() != [0.; 3]) {
        r.push(r.load, r.along, &mut u);
    }
    for (x, u) in b.iter_mut().zip(&u) {
        put(x, u);
    }
    let answer = wide(b, contacts, rows, limit, tolerance, extra, l);
    rows.iter().for_each(|r| contacts[r.contact as usize].impulse = r.impulse());
    answer
}

/// Sweeps from the state after the warm start; returns the largest squared impulse change of the last sweep and the
/// number of sweeps. `factors` as computed by `solve_with`.
pub(crate) fn sweeps(
    b: &mut [Body],
    contacts: &mut [Contact],
    factors: &[(M, f64, (V, V, [f64; 3]), V)],
    limit: usize,
    tolerance: f64,
    mut extra: impl FnMut(&mut [Body], &[Contact]) -> f64,
    local: Option<Local>,
) -> (f64, usize) {
    let fixed: Vec<bool> = b.iter().map(|x| x.inverse_mass == 0. && x.inverse_inertia == M::zeros()).collect();
    let mut rows: Vec<Row> = independent(contacts, &fixed)
        .into_iter()
        .map(|i| i as usize)
        .map(|i| Row::new(b, &contacts[i], i, &factors[i], &fixed))
        .collect();
    let write = |rows: &[Row], contacts: &mut [Contact]| rows.iter().for_each(|r| contacts[r.contact as usize].impulse = r.impulse());
    let mut u: Vec<Speed> = b.iter().map(take).collect();
    let mut residual = f64::INFINITY;
    let mut done = 0;
    let mut around = local.as_ref().map(|l| Around::new(&rows, &fixed, l));
    for _ in 0..limit {
        done += 1;
        for (x, u) in b.iter_mut().zip(&u) {
            put(x, u);
        }
        if crate::rolling::live() {
            write(&rows, contacts); // The rolling rows read the loads.
        }
        residual = extra(b, contacts);
        for (x, u) in b.iter().zip(&mut u) {
            *u = take(x);
        }
        for row in &mut rows {
            residual = residual.max(row.update(&mut u));
        }
        if residual <= tolerance * tolerance {
            break;
        }
        if let (Some(l), Some(around)) = (&local, &mut around) {
            around.settle(b, &mut rows, &mut u, &mut extra, l);
        }
    }
    write(&rows, contacts);
    for (x, u) in b.iter_mut().zip(&u) {
        put(x, u);
    }
    (residual, done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// A column of blocks on the ground under a heavy one: the load has to pass from contact to contact.
    fn column() -> (Vec<Body>, Vec<Contact>) {
        let count = 12;
        let body = |inverse_mass: f64| Body { velocity: V::new(0., 0., -5.), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() };
        let mut b = vec![Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() }];
        b.extend((1..=count).map(|i| body(if i == count { 0.05 } else { 1. })));
        let row = |i: usize| Contact { pair: [i, i + 1], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0., warm: None };
        (b, (0..count).map(row).collect())
    }

    /// Fastest block after so many sweeps, with momentum or without. At rest every contact carries what lies above it.
    fn left(limit: usize, momentum: bool) -> f64 {
        let (mut b, mut c) = column();
        let weight: f64 = b[1..].iter().map(|x| 5. / x.inverse_mass).sum();
        let (ask, arm, kept) = (Cell::new(Ask::All), RefCell::new(Vec::new()), RefCell::new(Kept::default()));
        let group: Vec<bool> = b.iter().map(|x| x.inverse_mass > 0.).collect();
        let touched = vec![false; b.len()];
        let mut extra = |_: &mut [Body], _: &[Contact]| {
            if ask.get() == Ask::State {
                *arm.borrow_mut() = vec![V::zeros(); 2]; // No arm: only its joint speeds.
            }
            0.
        };
        if momentum {
            let l = Local { touched: &touched, ask: &ask, arm: &arm, rounds: 64, settled: 1e-2, group: Some(&group), pinched: false, kept: &kept };
            solve_groups(&mut b, &mut c, limit, 0., &mut extra, &l);
        } else {
            crate::solve_with(&mut b, &mut c, limit, 0., true, |_, _| 0.);
        }
        for i in 1..b.len() {
            // Speeds and impulses always belong together.
            let up = c[i - 1].impulse.z - c.get(i).map_or(0., |c| c.impulse.z);
            assert!((b[i].velocity.z - (up * b[i].inverse_mass - 5.)).abs() < 1e-9 * weight);
        }
        assert!(c.iter().all(|c| c.impulse.z >= 0.));
        b.iter().map(|x| x.velocity.norm()).fold(0., f64::max)
    }

    #[test]
    fn momentum_carries_a_load_down_a_column_in_far_fewer_sweeps() {
        assert!(left(4000, true) < 1e-9 && left(20000, false) < 1e-6);
        let (with, without) = (left(200, true), left(200, false));
        assert!(with < 0.2 * without, "{with} {without}");
    }
}
