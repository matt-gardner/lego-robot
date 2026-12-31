//! What the real-time step (pile/realtime.rs) hands to its solver (cone.rs): bodies, the arm's joints, and slightly soft
//! contacts between them.
//!
//! A contact is a stiff spring on its gap, taken at the end of the step; it remembers the last step's load and friction,
//! so that a steady load needs no overlap.
//!
//! All speeds are those of the points at one common origin (v of the point there, then the spin). The speed between two
//! bodies is then just a difference, and a pair, however many points it has, is a single symmetric block of six.
use crate::sparse::{Six, Symbolic, FIXED};

pub type T = [f64; 3];
pub type S = [f64; 6];
pub const ZERO: Six = [[0.; 6]; 6];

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
    /// Part of the last load that is remembered.
    pub keep: f64,
}

/// How the solver goes about it.
#[derive(Clone, Copy, Debug)]
pub struct Path {
    /// Speeds, mm/s: how far from the exact law of contact it starts at most, where this solve starts (nearer if little is
    /// to be done), and how near it ends.
    pub begin: f64,
    pub near: f64,
    pub least: f64,
    /// Factor by which the product of load and gap speed shrinks per step.
    pub shrink: f64,
    /// Part of the way that a slip goes in each step.
    pub share: f64,
    /// How near to the sides of its cones a contact may come, as a share of the way there.
    pub hold: f64,
    pub steps: usize,
    /// Ends once no step changes a contact's speed by more than this, mm/s.
    pub settled: f64,
    /// Whether a solve goes the sure way (Newton's method with a line search) if after `steps` a step still changes a
    /// speed by more than `loose`, mm/s: such speeds would throw pieces about. The same if the speeds contain impulses,
    /// as speed in a contact's spring, that miss the contacts' cones by more than `missed`.
    pub sure: bool,
    pub loose: f64,
    pub missed: f64,
    /// Impulse that no contact can give, from which on a solve that is near enough is finished the sure way.
    pub neat: f64,
    /// Most solves with slips that stay, where slips that follow did not settle, and the speed (mm/s) by which contacts may
    /// still yield for a slip that is off.
    pub rounds: usize,
    pub agreed: f64,
}

#[derive(Clone, Debug)]
pub struct Spot {
    /// Of the point, from the common origin.
    pub at: T,
    pub normal: T,
    /// Negative: overlap.
    pub gap: f64,
    /// Stiffness of its springs, as a multiple of the law's.
    pub stiff: f64,
    pub mu: f64,
    /// On the second body; that of the last step before a solve, that of this one after it.
    pub impulse: T,
    /// Damping along the normal, impulse per speed, and the part of the impulse that the next step is to remember.
    pub damp: f64,
    pub kept: T,
    /// How far (mm) from the point its load holds against twisting about the normal, and against rolling: load times
    /// friction times these is the most torque it gives. Zero: a mere point.
    pub reach: [f64; 2],
    /// Torque on the second body, as `impulse` and as `kept`.
    pub couple: T,
    pub kept_couple: T,
}

impl Spot {
    /// `x` times the reach against twisting along the normal, and times that against rolling across it.
    pub fn reached(&self, x: &T) -> T {
        reached(&self.normal, &self.reach, x)
    }
}

pub fn reached(n: &T, reach: &[f64; 2], x: &T) -> T {
    let along = (reach[0] - reach[1]) * dot(n, x);
    std::array::from_fn(|k| reach[1] * x[k] + along * n[k])
}

/// Points between two bodies, or between a link of the arm and a body.
pub struct Pair {
    /// FIXED or a node; the arm is the last node.
    pub nodes: [usize; 2],
    /// For the arm: the link's speed from the joints' speeds (then nodes[1] is the arm), taken as the second body's.
    pub link: Option<Box<Six>>,
    pub spots: std::ops::Range<usize>,
    /// Torque per speed of turning (six numbers of a symmetric matrix: xx, yy, zz, xy, xz, yz) that slows rolling.
    pub drag: Option<S>,
}

impl Pair {
    /// Torque against turning at `w`.
    pub fn dragged(&self, w: &T) -> T {
        self.drag.map_or([0.; 3], |d| [d[0] * w[0] + d[3] * w[1] + d[4] * w[2], d[3] * w[0] + d[1] * w[1] + d[5] * w[2], d[4] * w[0] + d[5] * w[1] + d[2] * w[2]])
    }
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
    /// Largest change of a contact's speed in the last step, mm/s.
    pub change: f64,
    pub missed: f64,
    /// The largest impulse in the speeds that its contact cannot give.
    pub wrong: f64,
    /// Microseconds.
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
fn turned_times(m: &Six, x: &S) -> S {
    let mut y = [0.; 6];
    for i in 0..6 {
        for j in 0..6 {
            y[j] += m[i][j] * x[i];
        }
    }
    y
}
#[inline(always)]
fn add(to: &mut Six, k: &Six, sign: f64) {
    for r in 0..6 {
        for j in 0..6 {
            to[r][j] += sign * k[r][j];
        }
    }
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
}

/// A point: its pull on the second body, and its stiffness along n n' + slide d d' + twist (n d' + d n') + across.
pub struct Push {
    pub pull: T,
    pub n: T,
    pub along: f64,
    pub d: T,
    pub slide: f64,
    pub twist: f64,
    pub across: f64,
    pub turn: Option<Turn>,
}

/// What a point does against turning: its torque on the second body, d's part in the turning (per impulse and radian),
/// and its reach.
pub struct Turn {
    pub pull: T,
    pub d: T,
    pub reach: [f64; 2],
}

/// Add a pair's stiffness and pull to the equations.
#[inline(always)]
pub fn gather(pair: &Pair, speed: &S, at: impl Fn(usize) -> T, arm: usize, order: &Symbolic, h: &mut [Six], g: &mut [S], mut push: impl FnMut(usize) -> Push) {
    // Lower half: (0,0), (1,0) and (1,1) blocks of the pair's stiffness, and its pull.
    let (mut a, mut b, mut c, mut pull) = ([[0.; 3]; 3], [[0.; 3]; 3], [[0.; 3]; 3], [0.; 6]);
    for i in pair.spots.clone() {
        let Push { pull: p, n, along, d, slide, twist, across, turn } = push(i);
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
        if let Some(Turn { pull: torque, d: w, reach }) = turn {
            // The same stiffness with d = (d, w) and, across, the reaches squared.
            let m: T = std::array::from_fn(|k| slide * d[k] + twist * n[k]);
            let u = cross(&e, &m);
            let (far, more) = (reach[1] * reach[1], reach[0] * reach[0] - reach[1] * reach[1]);
            for r in 0..3 {
                pull[r + 3] += torque[r];
                for k in 0..3 {
                    b[r][k] += w[r] * m[k];
                    c[r][k] += u[r] * w[k] + w[r] * u[k] + slide * w[r] * w[k] + across * more * n[r] * n[k];
                }
                c[r][r] += across * far;
            }
        }
    }
    if let Some(d) = &pair.drag {
        let torque = pair.dragged(&[speed[3], speed[4], speed[5]]);
        (0..3).for_each(|k| pull[k + 3] -= torque[k]);
        for (r, k, x) in [(0, 0, d[0]), (1, 1, d[1]), (2, 2, d[2]), (0, 1, d[3]), (1, 0, d[3]), (0, 2, d[4]), (2, 0, d[4]), (1, 2, d[5]), (2, 1, d[5])] {
            c[r][k] += x;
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
