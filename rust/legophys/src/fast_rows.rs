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

type Six = [f64; 6];

struct Row {
    /// Per direction and body: weights of its speeds (velocity, spin); per body and direction: their change per unit
    /// impulse. Signs are those of the relative speed of body 1 against body 0.
    weigh: [[Six; 2]; 3],
    change: [[Six; 3]; 2],
    /// Impulse along the directions.
    impulse: [f64; 3],
    /// Speed along the tangents per unit normal impulse, and along the second per unit of the first.
    cross: [f64; 3],
    inverse_normal: f64,
    /// Tangential effective masses, inverted; 0 where there is none.
    inverse_tangent: [f64; 2],
    bias: f64,
    friction: f64,
    pair: [u32; 2],
    /// Skip marks: the last update was zero, and the versions of the bodies then.
    quiet: bool,
    seen: [u32; 2],
}

#[inline(always)]
fn dot(a: &Six, b: &Six) -> f64 {
    let x = [a[0] * b[0], a[1] * b[1]];
    let y = [a[2].mul_add(b[2], x[0]), a[3].mul_add(b[3], x[1])];
    a[4].mul_add(b[4], y[0]) + a[5].mul_add(b[5], y[1])
}

#[inline(always)]
fn add(u: &mut Six, by: &[Six; 3], x: &[f64; 3]) {
    for k in 0..6 {
        u[k] = by[0][k].mul_add(x[0], by[1][k].mul_add(x[1], by[2][k].mul_add(x[2], u[k])));
    }
}

fn six(a: V, b: V) -> Six {
    [a.x, a.y, a.z, b.x, b.y, b.z]
}

/// Repeated sweeps around the arm (LEGOPHYS_GRIP_LOCAL=N): after each sweep of all rows, the arm's own rows and every
/// row of the bodies it touches are swept again, up to N - 1 times. A light piece between heavy jaws converges slowly
/// and needs it; its contacts with the table and its neighbours must take part, or a push is solved against contacts
/// that stand still.
pub(crate) struct Local<'a> {
    pub touched: &'a [bool],
    /// While set, `extra` sweeps the arm's rows only.
    pub arm_only: &'a std::cell::Cell<bool>,
    pub rounds: usize,
    /// No further round once one changes no impulse by more than this.
    pub settled: f64,
}

impl Row {
    /// One update; returns the squared impulse change, or None for a row that is left out because nothing changed.
    #[inline(always)]
    fn update(&mut self, c: &mut Contact, u: &mut [Six], version: &mut [u32], fixed: &[bool]) -> Option<f64> {
        let [a, d] = self.pair.map(|i| i as usize);
        if self.quiet && self.seen == [version[a], version[d]] {
            return None;
        }
        let (ua, ud) = (u[a], u[d]);
        let speed = |k: usize| dot(&self.weigh[k][0], &ua) + dot(&self.weigh[k][1], &ud);
        let [old, along1, along2] = self.impulse;
        let load = (old - (speed(0) + self.bias) * self.inverse_normal).max(0.);
        let by = load - old;
        let next = if load == 0. {
            [0.; 3]
        } else {
            let d1 = -(speed(1) + self.cross[0] * by) * self.inverse_tangent[0];
            let d2 = -(speed(2) + self.cross[1] * by + self.cross[2] * d1) * self.inverse_tangent[1];
            let (x, y) = (along1 + d1, along2 + d2);
            let radius = if self.bias > 0. { 0. } else { self.friction * load };
            let size = x * x + y * y;
            let shrink = if size > radius * radius { radius / size.sqrt() } else { 1. };
            [load, x * shrink, y * shrink]
        };
        let delta = [by, next[1] - along1, next[2] - along2];
        self.quiet = delta == [0.; 3];
        if !self.quiet {
            self.impulse = next;
            for (i, change) in [a, d].into_iter().zip(&self.change) {
                if !fixed[i] {
                    add(&mut u[i], change, &delta);
                    version[i] = version[i].wrapping_add(1);
                }
            }
            // The directions of body 1 are the row's axes.
            let n = &self.weigh;
            let at = |k: usize| n[0][1][k] * next[0] + n[1][1][k] * next[1] + n[2][1][k] * next[2];
            c.impulse = V::new(at(0), at(1), at(2));
        }
        self.seen = [version[a], version[d]];
        Some(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
    }
}

fn put(x: &mut Body, u: &Six) {
    x.velocity = V::new(u[0], u[1], u[2]);
    x.spin = V::new(u[3], u[4], u[5]);
}

fn take(x: &Body, u: &mut Six, version: &mut u32) {
    let now = six(x.velocity, x.spin);
    if now != *u {
        *u = now;
        *version = version.wrapping_add(1);
    }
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
    let mut rows: Vec<Row> = contacts
        .iter()
        .zip(factors)
        .map(|(c, (k, m, (t1, t2, inv), kn))| {
            let axes = [c.normal, *t1, *t2];
            let of = |i: usize, sign: f64| {
                let body = &b[c.pair[i]];
                let r = c.arms[i];
                (
                    axes.map(|x| six(x * sign, r.cross(&x) * sign)),
                    axes.map(|x| six(x * (sign * body.inverse_mass), body.inverse_inertia * r.cross(&x) * sign)),
                )
            };
            let ((w0, c0), (w1, c1)) = (of(0, -1.), of(1, 1.));
            let inverse = |x: f64| if x > 0. { 1. / x } else { 0. };
            Row {
                weigh: [[w0[0], w1[0]], [w0[1], w1[1]], [w0[2], w1[2]]],
                change: [c0, c1],
                impulse: axes.map(|x| x.dot(&c.impulse)),
                cross: [t1.dot(kn), t2.dot(kn), t2.dot(&(k * t1))],
                inverse_normal: *m,
                inverse_tangent: [inverse(inv[0]), inverse(inv[2])],
                bias: c.bias,
                friction: c.friction,
                pair: [c.pair[0] as u32, c.pair[1] as u32],
                quiet: false,
                seen: [0; 2],
            }
        })
        .collect();
    let fixed: Vec<bool> = b.iter().map(|x| x.inverse_mass == 0. && x.inverse_inertia == M::zeros()).collect();
    let mut u: Vec<Six> = b.iter().map(|x| six(x.velocity, x.spin)).collect();
    let mut version = vec![0u32; b.len()];
    let mut residual = f64::INFINITY;
    let mut done = 0;
    let near: Vec<usize> = match &local {
        Some(l) => (0..rows.len()).filter(|&i| contacts[i].pair.iter().any(|&k| l.touched[k])).collect(),
        None => Vec::new(),
    };
    for _ in 0..limit {
        done += 1;
        for (x, u) in b.iter_mut().zip(&u) {
            put(x, u);
        }
        residual = extra(b, contacts);
        for ((x, u), version) in b.iter().zip(&mut u).zip(&mut version) {
            take(x, u, version);
        }
        for (row, c) in rows.iter_mut().zip(contacts.iter_mut()) {
            if let Some(change) = row.update(c, &mut u, &mut version, &fixed) {
                residual = residual.max(change);
            }
        }
        if residual <= tolerance * tolerance {
            break;
        }
        if let Some(l) = &local {
            let touched = || (0..l.touched.len()).filter(|&i| l.touched[i]);
            l.arm_only.set(true);
            for _ in 1..l.rounds {
                touched().for_each(|i| put(&mut b[i], &u[i]));
                let mut change = extra(b, contacts);
                touched().for_each(|i| take(&b[i], &mut u[i], &mut version[i]));
                for &i in &near {
                    if let Some(x) = rows[i].update(&mut contacts[i], &mut u, &mut version, &fixed) {
                        change = change.max(x);
                    }
                }
                if change <= l.settled * l.settled {
                    break;
                }
            }
            l.arm_only.set(false);
        }
    }
    for (x, u) in b.iter_mut().zip(&u) {
        put(x, u);
    }
    (residual, done)
}
