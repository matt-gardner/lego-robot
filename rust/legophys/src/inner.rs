//! The same step as soft.rs by an interior point method: every contact keeps its own load, slack and friction inside
//! their bounds and slows itself down where it would leave them, so that only the speeds are shared.
//!
//! Laws, with x = push - w v along the normal and q = held - w v across it: load p >= 0, slack s >= 0, p - s = x,
//! p s = 0; friction f within its bound b, q - f = l f, l >= 0, l (b^2 - f^2) = 0. The two products start above 0
//! and shrink with every step.
use crate::newton::{Six, Symbolic, FIXED};
use crate::soft::{add, cross, dot, times, turned_times, Cost, Law, Pair, Problem, S, T};
use std::time::Instant;

const ZERO: Six = [[0.; 6]; 6];

/// A point: its pull on the second body, and its stiffness along n n' + slide d d' + twist (n d' + d n') + across.
pub(crate) struct Push {
    pub pull: T,
    pub n: T,
    pub along: f64,
    pub d: T,
    pub slide: f64,
    pub twist: f64,
    pub across: f64,
}

/// Add a pair's stiffness and pull to the equations.
#[inline(always)]
pub(crate) fn gather(pair: &Pair, at: impl Fn(usize) -> T, arm: usize, order: &Symbolic, h: &mut [Six], g: &mut [S], mut push: impl FnMut(usize) -> Push) {
    // Lower half: (0,0), (1,0) and (1,1) blocks of the pair's stiffness, and its pull.
    let (mut a, mut b, mut c, mut pull) = ([[0.; 3]; 3], [[0.; 3]; 3], [[0.; 3]; 3], [0.; 6]);
    for i in pair.spots.clone() {
        let Push { pull: p, n, along, d, slide, twist, across } = push(i);
        let e = at(i);
        let t = cross(&e, &p);
        (0..3).for_each(|k| { pull[k] += p[k]; pull[k + 3] += t[k]; });
        let mut s = [[0.; 3]; 3];
        for r in 0..3 {
            for k in 0..3 {
                s[r][k] = along * n[r] * n[k] + slide * d[r] * d[k] + twist * (n[r] * d[k] + d[r] * n[k]);
            }
            s[r][r] += across;
        }
        // [at] s, row by row, and that times [at]'.
        let mut t = [[0.; 3]; 3];
        for k in 0..3 {
            t[0][k] = e[1] * s[2][k] - e[2] * s[1][k];
            t[1][k] = e[2] * s[0][k] - e[0] * s[2][k];
            t[2][k] = e[0] * s[1][k] - e[1] * s[0][k];
        }
        for r in 0..3 {
            for k in 0..3 {
                a[r][k] += s[r][k];
                b[r][k] += t[r][k];
            }
            c[r][0] += t[r][2] * e[1] - t[r][1] * e[2];
            c[r][1] += t[r][0] * e[2] - t[r][2] * e[0];
            c[r][2] += t[r][1] * e[0] - t[r][0] * e[1];
        }
    }
    let mut k = ZERO;
    for r in 0..3 {
        for j in 0..3 {
            k[r][j] = a[r][j];
            k[r + 3][j] = b[r][j];
            k[j][r + 3] = b[r][j];
            k[r + 3][j + 3] = c[r][j];
        }
    }
    let [p, q] = pair.nodes;
    if p != FIXED {
        add(&mut h[order.at(p, p).0], &k, 1.);
        (0..6).for_each(|j| g[p][j] -= pull[j]);
    }
    if q == FIXED {
        return;
    }
    match &pair.link {
        None => {
            add(&mut h[order.at(q, q).0], &k, 1.);
            (0..6).for_each(|j| g[q][j] += pull[j]);
            if p != FIXED {
                add(&mut h[order.at(p, q).0], &k, -1.);
            }
        }
        Some(l) => {
            let mut kl = ZERO;
            for r in 0..6 {
                for j in 0..6 {
                    (0..6).for_each(|m| kl[r][m] += k[r][j] * l[j][m]);
                }
            }
            let own = &mut h[order.at(arm, arm).0];
            for r in 0..6 {
                for j in 0..6 {
                    (0..6).for_each(|m| own[j][m] += l[r][j] * kl[r][m]);
                }
            }
            let pull = turned_times(l, &pull);
            (0..6).for_each(|j| g[arm][j] += pull[j]);
            if p != FIXED {
                // The arm is last, so this block stands below body p: arm by body.
                let (at, turned) = order.at(arm, p);
                debug_assert!(!turned);
                for r in 0..6 {
                    for j in 0..6 {
                        h[at][j][r] -= kl[r][j];
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Point {
    at: T,
    n: T,
    /// Impulse per speed along the normal: the spring's and the damping's.
    firm: f64,
    push: f64,
    held: T,
    bound: f64,
    v: T,
    /// Load, slack, friction and its multiplier.
    p: f64,
    s: f64,
    f: T,
    l: f64,
    /// Of this step: aims at no change of speed, and shares of the stiffness.
    aim: (f64, T),
    share: f64,
    part: f64,
    bend: f64,
    room: f64,
    /// The impulse that the speeds have in them: the forecast of the last step, before the bounds.
    given: T,
}

/// How the products shrink: at first, per step, at last (relative to w `begin` squared, and to the bound squared).
#[derive(Clone, Copy, Debug)]
pub struct Path {
    /// Speed, mm/s.
    pub begin: f64,
    pub rub: f64,
    pub shrink: f64,
    pub least: f64,
    /// How near to its bounds a contact may come, relative to the products.
    pub hold: f64,
    /// How many times its limit of steps a solve may take while a step still changes a speed by more than `loose`, mm/s:
    /// such speeds would throw pieces about.
    pub patience: usize,
    pub loose: f64,
}

impl Problem {
    pub fn inner(&mut self, law: &Law, path: &Path, u: &mut [S], order: &Symbolic, limit: usize, settled: f64) -> Cost {
        let (n, w) = (self.mass.len(), law.weight);
        let arm = n - 1;
        let clock = Instant::now();
        let mut cost = Cost::default();
        let start = self.point_speeds(u);
        let mut points: Vec<Point> = self.spots.iter().zip(start).map(|(s, v)| {
            let along = dot(&s.normal, &s.impulse);
            // Damping counts in full only for what touches already; elsewhere it must not act before the gap is closed.
            let firm = w + s.damp;
            let closing = if along > 0. { w } else { firm };
            let push = law.keep * along.max(0.) - if s.gap > 0. { closing * s.gap / law.step } else { w * s.gap / (law.step + law.ease) };
            let held: T = std::array::from_fn(|k| s.impulse[k] - along * s.normal[k]);
            // The friction bound follows the last step's load, or the one that an earlier pass of this step has found.
            let bearing = s.load.unwrap_or(along);
            // Next to nothing counts as nothing: the square of a load that fades from tick to tick would become 0.
            let bound = if bearing > 1e-6 { s.mu * bearing } else { 0. };
            let x = push - firm * dot(&s.normal, &v);
            let root = (x * x + 4. * (w * path.begin).powi(2)).sqrt();
            let p = 0.5 * (x + root);
            // Friction starts at the last one, a little inside its bound.
            let size = dot(&held, &held).sqrt();
            let f = if size > 0.9 * bound { held.map(|h| h * 0.9 * bound / size) } else { held };
            let room = bound * bound - dot(&f, &f);
            let l = if bound > 0. { path.rub * bound * bound / room } else { 0. };
            Point { at: s.at, n: s.normal, firm, push, held, bound, v, p, s: p - x, f, l, aim: (0., [0.; 3]), share: 0., part: 0., bend: 0., room, given: [0.; 3] }
        }).collect();
        let (mut h, mut g) = (vec![ZERO; order.blocks()], vec![[0.; 6]; n]);
        let (mut x, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        let (mut mu, mut rub) = ((w * path.begin).powi(2), path.rub);
        for _ in 0..limit {
            cost.steps += 1;
            let began = Instant::now();
            for c in &mut points {
                let along = dot(&c.n, &c.v);
                let x = c.push - c.firm * along;
                let both = 1. / (c.p + c.s);
                c.share = c.p * both;
                c.aim.0 = (mu + c.p * (x + c.s)) * both;
                if c.bound > 0. {
                    // (1 + l) df + (2 l / room) f f' df = dq + miss - f (goal - l room) / room
                    let q: T = std::array::from_fn(|k| c.held[k] - w * (c.v[k] - along * c.n[k]));
                    let over = rub * c.bound * c.bound / c.room - c.l;
                    let right: T = std::array::from_fn(|k| q[k] - c.f[k] * (1. + c.l + over));
                    c.part = 1. / (1. + c.l);
                    let steep = 2. * c.l / c.room;
                    c.bend = c.part * steep / (1. + c.l + steep * dot(&c.f, &c.f));
                    let turn = c.bend * dot(&c.f, &right);
                    c.aim.1 = std::array::from_fn(|k| c.f[k] + c.part * right[k] - turn * c.f[k]);
                }
            }
            h.fill(ZERO);
            for i in 0..n {
                let off: S = std::array::from_fn(|k| self.free[i][k] - u[i][k]);
                g[i] = times(&self.mass[i], &off);
                h[order.at(i, i).0] = self.mass[i];
            }
            for pair in &self.pairs {
                gather(pair, |i| points[i].at, arm, order, &mut h, &mut g, |i| {
                    let c = &points[i];
                    Push { pull: std::array::from_fn(|k| c.aim.0 * c.n[k] + c.aim.1[k]), n: c.n, along: c.firm * c.share - w * c.part, d: c.f, slide: -w * c.bend, twist: 0., across: w * c.part }
                });
            }
            cost.assembly += began.elapsed().as_secs_f64() * 1e6;
            let began = Instant::now();
            order.factor(&mut h);
            (0..n).for_each(|i| x[order.place(i)] = g[i]);
            order.solve(&h, &mut x);
            (0..n).for_each(|i| du[i] = x[order.place(i)]);
            cost.factor += began.elapsed().as_secs_f64() * 1e6;
            let mut largest = 0f64;
            for i in 0..n {
                (0..6).for_each(|k| u[i][k] += du[i][k]);
            }
            for pair in &self.pairs {
                let r = self.between(pair, &du);
                for c in &mut points[pair.spots.clone()] {
                    let t = cross(&[r[3], r[4], r[5]], &c.at);
                    let dv = [r[0] + t[0], r[1] + t[1], r[2] + t[2]];
                    largest = largest.max(dot(&dv, &dv));
                    let along = dot(&c.n, &dv);
                    c.given = std::array::from_fn(|k| (c.aim.0 - c.firm * c.share * along) * c.n[k]);
                    (0..3).for_each(|k| c.v[k] += dv[k]);
                    // The load follows its forecast where that leaves slack; the slack always fits the speed, or load
                    // and slack could both vanish before they agree with it, and the point would be stuck.
                    let least = path.hold * mu.sqrt();
                    let x = c.push - c.firm * dot(&c.n, &c.v);
                    c.p = (c.aim.0 - c.firm * c.share * along).max(x.max(0.) + least);
                    c.s = c.p - x;
                    if c.bound > 0. {
                        let across: T = std::array::from_fn(|k| dv[k] - along * c.n[k]);
                        let turn = c.bend * dot(&c.f, &across);
                        let f: T = std::array::from_fn(|k| c.aim.1[k] - w * (c.part * across[k] - turn * c.f[k]));
                        (0..3).for_each(|k| c.given[k] += f[k]);
                        let edge = c.bound * (1. - path.hold * rub.min(1.));
                        let size = dot(&f, &f).sqrt();
                        c.f = if size > edge { f.map(|x| x * edge / size) } else { f };
                        c.room = c.bound * c.bound - dot(&c.f, &c.f);
                        let along = dot(&c.n, &c.v);
                        let q: T = std::array::from_fn(|k| c.held[k] - w * (c.v[k] - along * c.n[k]));
                        c.l = (dot(&q, &q).sqrt() / c.bound - 1.).max(path.hold * rub * c.bound * c.bound / c.room);
                    }
                }
            }
            cost.change = largest.sqrt();
            if cost.change < settled && mu <= (w * path.least).powi(2) {
                break;
            }
            mu = (mu * path.shrink).max((w * path.least).powi(2));
            rub = (rub * path.shrink).max(1e-6);
        }
        for (s, c) in self.spots.iter_mut().zip(&points) {
            // What damping gives is not remembered: it would add up instead of calming anything.
            let load = (c.p + s.damp * dot(&c.n, &c.v)).clamp(0., 2. * c.p);
            s.kept = std::array::from_fn(|k| load * c.n[k] + c.f[k]);
            s.impulse = c.given;
        }
        cost.rest = clock.elapsed().as_secs_f64() * 1e6 - cost.assembly - cost.factor;
        cost
    }
}
