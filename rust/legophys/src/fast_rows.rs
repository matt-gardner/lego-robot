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

/// LEGOPHYS_TRUE_SLIP=1: friction of a sliding contact points exactly against its slip.
pub(crate) fn true_slip() -> bool {
    crate::env_flag!("LEGOPHYS_TRUE_SLIP")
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

    /// The impulse in space.
    fn impulse(&self) -> V {
        let t = &self.tangents;
        V::from_fn(|k, _| self.normal[k] * self.load + t[k][0] * self.along[0] + t[k][1] * self.along[1])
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
                // Sliding: the step must be the same along both tangents, or friction comes to rest against the speed
                // weighted by the two masses instead of against the speed.
                let (x, y) = if true_slip() {
                    let stiff = |i: usize| if self.inverse_tangent[i] > 0. { 1. / self.inverse_tangent[i] } else { 0. };
                    let most = stiff(0).max(stiff(1)) + self.second.abs();
                    let step = if most > 0. { 1. / most } else { 0. };
                    (self.along[0] - s[0] * step, self.along[1] - s[1] * step)
                } else {
                    (x, y)
                };
                let shrink = (radius / x.mul_add(x, y * y).sqrt()).min(1.);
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
    let mut near: Vec<usize> = match &local {
        Some(l) => (0..rows.len()).filter(|&i| rows[i].pair.iter().any(|&k| l.touched[k as usize])).collect(),
        None => Vec::new(),
    };
    near.sort_by_key(|&i| rows[i].contact);
    let touched: Vec<usize> = local.iter().flat_map(|l| (0..l.touched.len()).filter(|&i| l.touched[i])).collect();
    let (mut going, mut now) = (Momentum::default(), Vec::new());
    // The moving bodies of the near rows; what the direction of these rows does to their speeds, per body; and their
    // speeds before a round.
    let mut around: Vec<usize> = near.iter().flat_map(|&i| rows[i].pair).map(|i| i as usize).filter(|&i| !fixed[i]).collect();
    around.sort_unstable();
    around.dedup();
    let mut way = vec![Speed::ZERO; if near.is_empty() { 0 } else { b.len() }];
    let mut before = vec![Speed::ZERO; around.len()];
    let mut gone: Vec<(usize, V)> = Vec::new();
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
        if let Some(l) = &local {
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
            ask(Ask::Report, b, &mut u);
            gather(&rows, &mut going.from);
            going.along.clear();
            going.along.resize(going.from.len(), V::zeros());
            going.size = 0.;
            around.iter().for_each(|&i| way[i] = Speed::ZERO);
            let (mut best, mut since) = (f64::INFINITY, 0);
            for round in 1..l.rounds {
                let mut change = ask(Ask::Arm, b, &mut u);
                before.iter_mut().zip(&around).for_each(|(x, &i)| *x = u[i]);
                for &i in &near {
                    change = change.max(rows[i].update(&mut u));
                }
                // Between two laws (stick or slip) the rounds can go in circles; more of them would not help.
                since = if change < 0.5 * best { 0 } else { since + 1 };
                best = best.min(change);
                if change <= l.settled * l.settled || since == STUCK || round + 1 == l.rounds {
                    crate::narrow_profile::rounds(round, if change <= l.settled * l.settled { 0 } else if since == STUCK { 1 } else { 2 });
                    break;
                }
                gather(&rows, &mut now);
                let arm = now.len() - near.len();
                // Speeds follow impulses linearly: what this round did to them is what its steps do.
                before.iter_mut().zip(&around).for_each(|(x, &i)| *x = u[i].less(x));
                let keep = going.after(&now, |i, by| {
                    if i >= arm {
                        gone.push((i - arm, by));
                    }
                });
                around.iter().for_each(|&i| way[i].mix(keep, &Speed::ZERO));
                for (i, by) in gone.drain(..) {
                    rows[near[i]].push(-by.x, [-by.y, -by.z], &mut way);
                }
                if keep > 0. {
                    l.arm.borrow_mut().copy_from_slice(&going.along[..arm]);
                    ask(Ask::Add, b, &mut u);
                    for (&i, by) in near.iter().zip(&going.along[arm..]) {
                        rows[i].nudge(by);
                    }
                    around.iter().for_each(|&i| u[i].mix(1., &way[i]));
                }
                before.iter().zip(&around).for_each(|(x, &i)| way[i].mix(1., x));
                going.include(&now);
            }
            l.ask.set(Ask::All);
        }
    }
    write(&rows, contacts);
    for (x, u) in b.iter_mut().zip(&u) {
        put(x, u);
    }
    (residual, done)
}
