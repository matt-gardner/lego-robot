//! One implicit step with slightly soft contacts: Newton's method on the speeds of all bodies and the arm's joints.
//!
//! A contact is a stiff spring on its gap, taken at the end of the step; friction is a spring that remembers the last
//! step's friction and gives way at mu times the load. With that bound held for a moment the speeds minimise a convex
//! function, so a step with a line search always gets closer, and from the last step's speeds a few are enough.
//!
//! All speeds are those of the points at one common origin (v of the point there, then the spin). The speed between two
//! bodies is then just a difference, and a pair, however many points it has, is a single symmetric block of six.
use crate::newton::{Six, Symbolic, FIXED};
use std::time::Instant;

pub type T = [f64; 3];
pub type S = [f64; 6];
const ZERO: Six = [[0.; 6]; 6];

/// Stiffness of a contact and time in which overlap is pushed out.
#[derive(Clone, Copy, Debug)]
pub struct Law {
    /// Impulse per speed: stiffness times step squared.
    pub weight: f64,
    /// Seconds that overlap takes to fall by a factor of e, on top of the step.
    pub ease: f64,
    /// Gap (mm) below which a load that is remembered yields as slowly.
    pub hair: f64,
    pub step: f64,
    /// Share of the last load that is remembered.
    pub keep: f64,
    /// Speed (mm/s) over which the stiffness is rounded in the first step, and by how much less in each further one.
    pub round: f64,
    pub shrink: f64,
    /// Steps in which the friction bound follows the load; after that it stays.
    pub follow: usize,
    /// Sweeps over the bodies, each settled against its neighbours as they are, before every step.
    pub sweeps: usize,
    /// How many steps the cost may be above an earlier one; 0: an exact line search in every step.
    pub memory: usize,
    /// Print every step.
    pub trace: bool,
}

#[derive(Clone, Debug)]
pub struct Spot {
    /// Of the point, from the common origin.
    pub at: T,
    pub normal: T,
    /// Negative: overlap.
    pub gap: f64,
    pub mu: f64,
    /// On the second body; that of the last step before a solve, that of this one after it.
    pub impulse: T,
    /// Damping along the normal, impulse per speed, and the part of the impulse that the next step is to remember.
    pub damp: f64,
    pub kept: T,
    /// The load that bounds friction, if not the last step's.
    pub load: Option<f64>,
}

/// Points between two bodies, or between a link of the arm and a body.
pub struct Pair {
    /// FIXED or a node; the arm is the last node.
    pub nodes: [usize; 2],
    /// For the arm: the link's speed from the joints' speeds (then nodes[1] is the arm), taken as the second body's.
    pub link: Option<Box<Six>>,
    pub spots: std::ops::Range<usize>,
}

pub struct Problem {
    /// About the common origin; the arm's is that of its joints.
    pub mass: Vec<Six>,
    pub free: Vec<S>,
    pub pairs: Vec<Pair>,
    pub spots: Vec<Spot>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Cost {
    pub steps: usize,
    pub searches: usize,
    /// Largest change of a contact's speed in the last step, mm/s.
    pub change: f64,
    /// Microseconds.
    pub order: f64,
    pub assembly: f64,
    pub factor: f64,
    pub rest: f64,
}

#[inline(always)]
pub fn dot(a: &T, b: &T) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
pub fn cross(a: &T, b: &T) -> T {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
pub fn times(m: &Six, x: &S) -> S {
    let mut y = [0.; 6];
    for i in 0..6 {
        for j in 0..6 {
            y[i] += m[i][j] * x[j];
        }
    }
    y
}
#[inline(always)]
pub fn turned_times(m: &Six, x: &S) -> S {
    let mut y = [0.; 6];
    for i in 0..6 {
        for j in 0..6 {
            y[j] += m[i][j] * x[i];
        }
    }
    y
}
fn inner(a: &S, b: &S) -> f64 {
    (0..6).map(|k| a[k] * b[k]).sum()
}

/// What a spot needs over and over.
#[derive(Clone, Copy)]
struct Fixed {
    at: T,
    n: T,
    /// Normal impulse at rest, and the friction that is remembered.
    push: f64,
    held: T,
}

/// Impulse of a spot at a speed: normal load before it is cut off at 0, the friction spring q, and how much of q remains
/// as friction (1: sticks).
#[inline(always)]
fn answer(f: &Fixed, bound: f64, w: f64, v: &T) -> (f64, T, f64) {
    let along = dot(&f.n, v);
    let q: T = std::array::from_fn(|k| f.held[k] - w * (v[k] - along * f.n[k]));
    let size = dot(&q, &q);
    (f.push - w * along, q, if size <= bound * bound { 1. } else { bound / size.sqrt() })
}

impl Problem {
    pub fn between(&self, p: &Pair, u: &[S]) -> S {
        let [a, b] = p.nodes;
        let mut v = if b == FIXED { [0.; 6] } else if let Some(l) = &p.link { times(l, &u[b]) } else { u[b] };
        if a != FIXED {
            (0..6).for_each(|k| v[k] -= u[a][k]);
        }
        v
    }

    /// One Newton step for each body on its own.
    fn sweep(&self, fixed: &[Fixed], bound: &[f64], w: f64, u: &mut [S], near: &[Vec<usize>]) {
        for i in 0..near.len() - 1 {
            // Pull on the body at its present speed, and its stiffness if asked for.
            let look = |u: &[S], mut k: Option<&mut Six>| -> S {
                let off: S = std::array::from_fn(|j| self.free[i][j] - u[i][j]);
                let mut g = times(&self.mass[i], &off);
                for &c in &near[i] {
                    let pair = &self.pairs[c];
                    let r = self.between(pair, u);
                    let sign = if pair.nodes[0] == i { -1. } else { 1. };
                    for s in pair.spots.clone() {
                        let f = &fixed[s];
                        let c = cross(&[r[3], r[4], r[5]], &f.at);
                        let (x, q, part) = answer(f, bound[s], w, &[r[0] + c[0], r[1] + c[1], r[2] + c[2]]);
                        if x <= 0. && part == 0. {
                            continue;
                        }
                        let load = x.max(0.);
                        let p: T = std::array::from_fn(|k| load * f.n[k] + part * q[k]);
                        let t = cross(&f.at, &p);
                        (0..3).for_each(|k| { g[k] += sign * p[k]; g[k + 3] += sign * t[k]; });
                        if let Some(k) = &mut k {
                            let mut line = |d: &T, w: f64| {
                                let t = cross(&f.at, d);
                                let l = [d[0], d[1], d[2], t[0], t[1], t[2]];
                                for a in 0..6 {
                                    for b in 0..6 {
                                        k[a][b] += w * l[a] * l[b];
                                    }
                                }
                            };
                            let size = dot(&q, &q);
                            for axis in 0..3 {
                                line(&std::array::from_fn(|k| if k == axis { 1. } else { 0. }), w * part);
                            }
                            line(&f.n, w * (if x > 0. { 1. } else { 0. } - part));
                            if part < 1. && part > 0. {
                                line(&q, -w * part / size);
                            }
                        }
                    }
                }
                g
            };
            let mut k = self.mass[i];
            let g = look(u, Some(&mut k));
            let d = solve_six(&mut k, &g);
            let start = u[i];
            let first = inner(&g, &d);
            let (mut low, mut high, mut at_low, mut t) = (0., f64::INFINITY, first, 1.);
            for _ in 0..4 {
                u[i] = std::array::from_fn(|j| start[j] + t * d[j]);
                let s = inner(&look(u, None), &d);
                if s >= -0.1 * first {
                    if s <= 0.1 * first || high.is_infinite() {
                        break;
                    }
                    (low, at_low) = (t, s);
                } else {
                    high = t;
                }
                t = if s < 0. { low + (high - low) * at_low / (at_low - s) } else { 0.5 * (low + high) };
            }
        }
    }

    /// Speeds of all points: of the second body against the first.
    pub fn point_speeds(&self, u: &[S]) -> Vec<T> {
        self.pairs.iter().flat_map(|p| {
            let r = self.between(p, u);
            self.spots[p.spots.clone()].iter().map(move |s| {
                let c = cross(&[r[3], r[4], r[5]], &s.at);
                [r[0] + c[0], r[1] + c[1], r[2] + c[2]]
            })
        }).collect()
    }

    pub fn joined(&self) -> Vec<(usize, usize)> {
        let mut j: Vec<_> = self.pairs.iter().filter(|p| !p.nodes.contains(&FIXED)).map(|p| (p.nodes[0].min(p.nodes[1]), p.nodes[0].max(p.nodes[1]))).collect();
        j.sort_unstable();
        j.dedup();
        j
    }

    /// Improve the speeds `u` until no contact's speed changes by more than `settled` in a step, at most `limit` steps.
    pub fn solve(&mut self, law: &Law, u: &mut [S], order: &Symbolic, limit: usize, settled: f64) -> Cost {
        let (n, m, w) = (self.mass.len(), self.spots.len(), law.weight);
        let mut cost = Cost::default();
        let clock = Instant::now();
        let mut bound: Vec<f64> = self.spots.iter().map(|s| s.mu * dot(&s.normal, &s.impulse).max(0.)).collect();
        let fixed: Vec<Fixed> = self.spots.iter().map(|s| {
            let along = dot(&s.normal, &s.impulse);
            Fixed {
                at: s.at,
                n: s.normal,
                // The load is remembered like the friction: a steady one needs no overlap, which only shifts it until
                // it is gone.
                push: law.keep * along.max(0.) - w * s.gap / if s.gap > 0. { law.step } else { law.step + law.ease },
                held: std::array::from_fn(|k| s.impulse[k] - along * s.normal[k]),
            }
        }).collect();
        let speeds = |p: &Self, u: &[S], out: &mut Vec<T>| {
            out.clear();
            for pair in &p.pairs {
                let r = p.between(pair, u);
                let (v, spin) = ([r[0], r[1], r[2]], [r[3], r[4], r[5]]);
                for f in &fixed[pair.spots.clone()] {
                    let c = cross(&spin, &f.at);
                    out.push([v[0] + c[0], v[1] + c[1], v[2] + c[2]]);
                }
            }
        };
        let mut v = Vec::with_capacity(m);
        speeds(self, u, &mut v);
        let (mut h, mut g, mut dv) = (vec![ZERO; order.blocks()], vec![[0.; 6]; n], Vec::with_capacity(m));
        let (mut x, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        let arm = n - 1;
        let mut near: Vec<Vec<usize>> = vec![Vec::new(); if law.sweeps > 0 { n } else { 0 }];
        if law.sweeps > 0 {
            for (k, p) in self.pairs.iter().enumerate() {
                p.nodes.iter().filter(|&&b| b != FIXED && b != arm).for_each(|&b| near[b].push(k));
            }
        }
        let mut level: Vec<f64> = vec![0.];
        for _ in 0..limit {
            cost.steps += 1;
            let soften = law.shrink.powi(cost.steps as i32 - 1) * (law.round > 0.) as u8 as f64;
            let round = 2. * w * law.round * soften;
            let began = Instant::now();
            for _ in 0..law.sweeps {
                self.sweep(&fixed, &bound, w, u, &near);
            }
            if law.sweeps > 0 {
                speeds(self, u, &mut v);
            }
            h.fill(ZERO);
            for i in 0..n {
                let off: S = std::array::from_fn(|k| self.free[i][k] - u[i][k]);
                g[i] = times(&self.mass[i], &off);
                h[order.at(i, i).0] = self.mass[i];
            }
            for pair in &self.pairs {
                // Lower half: (0,0), (1,0) and (1,1) blocks of the pair's stiffness, and its pull.
                let (mut a, mut b, mut c, mut pull) = ([[0.; 3]; 3], [[0.; 3]; 3], [[0.; 3]; 3], [0.; 6]);
                let mut any = false;
                for i in pair.spots.clone() {
                    let f = &fixed[i];
                    let (x, q, part) = answer(f, bound[i], w, &v[i]);
                    // The pull is exact. The stiffness is rounded at both corners, less with every step: a step then
                    // feels the points it is about to run into.
                    let share = if round > 0. { 0.5 + 0.5 * x / (x * x + round * round).sqrt() } else if x > 0. { 1. } else { 0. };
                    // Friction does not ask whether the point is loaded now: that jump would leave no function to minimise.
                    if share < 1e-3 && part == 0. {
                        continue;
                    }
                    let load = x.max(0.);
                    any = true;
                    let p: T = std::array::from_fn(|k| load * f.n[k] + part * q[k]);
                    let t = cross(&f.at, &p);
                    (0..3).for_each(|k| { pull[k] += p[k]; pull[k + 3] += t[k]; });
                    // w share n n', w part (1 - n n' - q q' / q q) across, and less than that along q where it slides.
                    let (along, across) = (w * (share - part), w * part);
                    let slide = if part < 1. && part > 0. { across * (soften * part * part - 1.) / dot(&q, &q) } else { 0. };
                    let mut s = [[0.; 3]; 3];
                    for r in 0..3 {
                        for k in 0..3 {
                            s[r][k] = along * f.n[r] * f.n[k] + slide * q[r] * q[k];
                        }
                        s[r][r] += across;
                    }
                    // [at] s, row by row, and that times [at]'.
                    let e = &f.at;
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
                if !any {
                    continue;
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
                    continue;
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
            cost.assembly += began.elapsed().as_secs_f64() * 1e6;
            let began = Instant::now();
            order.factor(&mut h);
            (0..n).for_each(|i| x[order.place(i)] = g[i]);
            order.solve(&h, &mut x);
            (0..n).for_each(|i| du[i] = x[order.place(i)]);
            cost.factor += began.elapsed().as_secs_f64() * 1e6;
            // How far: where the slope along the step ends.
            speeds(self, &du, &mut dv);
            let (mut flat, mut steep) = (0., 0.);
            for i in 0..n {
                let md = times(&self.mass[i], &du[i]);
                let off: S = std::array::from_fn(|k| u[i][k] - self.free[i][k]);
                flat += inner(&md, &off);
                steep += inner(&md, &du[i]);
            }
            let slope = |t: f64| -> (f64, f64) {
                let (mut s, mut c) = (flat + t * steep, steep);
                for i in 0..m {
                    let (f, d) = (&fixed[i], &dv[i]);
                    let at: T = std::array::from_fn(|k| v[i][k] + t * d[k]);
                    let (x, q, part) = answer(f, bound[i], w, &at);
                    let (dn, dd, dq) = (dot(&f.n, d), dot(d, d), dot(&q, d));
                    let (load, share) = if x > 0. { (x, 1.) } else { (0., 0.) };
                    s -= load * dn + part * dq;
                    c += w * (share * dn * dn + part * (dd - dn * dn - if part < 1. { dq * dq / dot(&q, &q) } else { 0. }));
                }
                (s, c)
            };
            let mut full = false;
            if law.memory > 0 {
                // The whole step will do unless the cost rises above the highest of the last few.
                let energy = |t: f64| -> f64 {
                    let mut e = t * flat + 0.5 * t * t * steep;
                    for i in 0..m {
                        let at: T = std::array::from_fn(|k| v[i][k] + t * dv[i][k]);
                        let (x, q, _) = answer(&fixed[i], bound[i], w, &at);
                        let size = dot(&q, &q);
                        let b = bound[i];
                        e += (if x > 0. { 0.5 * x * x } else { 0. } + if size <= b * b { 0.5 * size } else { b * size.sqrt() - 0.5 * b * b }) / w;
                    }
                    e
                };
                let (now, then) = (energy(0.), energy(1.));
                // Energies are relative to this step's start; `gone` is what the steps before have taken off.
                let gone = *level.last().unwrap_or(&0.);
                let first = level.len().saturating_sub(law.memory);
                let highest = level[first..].iter().fold(gone, |a, &b| a.max(b));
                if gone + then - now <= highest {
                    full = true;
                    level.push(gone + then - now);
                }
                cost.searches += 2;
            }
            let (mut low, mut high, mut t) = (0., f64::INFINITY, 1.);
            let whole = if full { 0. } else { slope(0.).0.abs() };
            for _ in 0..if full { 0 } else { 12 } {
                cost.searches += 1;
                let (s, c) = slope(t);
                if s.abs() <= 0.1 * whole {
                    break;
                }
                if s < 0. { low = t } else { high = t }
                let next = t - s / c;
                t = if next > low && next < high { next } else if high.is_finite() { 0.5 * (low + high) } else { 2. * t };
            }
            let mut largest = 0f64;
            for i in 0..n {
                (0..6).for_each(|k| u[i][k] += t * du[i][k]);
            }
            for i in 0..m {
                (0..3).for_each(|k| v[i][k] += t * dv[i][k]);
                largest = largest.max(dot(&dv[i], &dv[i]));
                if cost.steps <= law.follow {
                    bound[i] = self.spots[i].mu * answer(&fixed[i], 0., w, &v[i]).0.max(0.);
                }
            }
            // What is left to do is the whole step, not the part of it that was taken.
            cost.change = largest.sqrt();
            if law.trace {
                eprintln!("   step {} t {t:.3} change {:.3}", cost.steps, cost.change);
            }
            if cost.change < settled {
                break;
            }
        }
        for i in 0..m {
            let (x, q, part) = answer(&fixed[i], bound[i], w, &v[i]);
            let load = x.max(0.);
            self.spots[i].impulse = std::array::from_fn(|k| load * fixed[i].n[k] + part * q[k]);
        }
        cost.rest = clock.elapsed().as_secs_f64() * 1e6 - cost.assembly - cost.factor;
        cost
    }
}

/// a x = b for a symmetric positive block; a is used up.
fn solve_six(a: &mut Six, b: &S) -> S {
    let l = crate::newton::cholesky(a);
    let mut x = *b;
    for j in 0..6 {
        for m in 0..j {
            x[j] -= l[j][m] * x[m];
        }
        x[j] *= l[j][j];
    }
    for j in (0..6).rev() {
        for m in j + 1..6 {
            x[j] -= l[m][j] * x[m];
        }
        x[j] *= l[j][j];
    }
    x
}

#[inline(always)]
pub fn add(to: &mut Six, k: &Six, sign: f64) {
    for r in 0..6 {
        for j in 0..6 {
            to[r][j] += sign * k[r][j];
        }
    }
}
