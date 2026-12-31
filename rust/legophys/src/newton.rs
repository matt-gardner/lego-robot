//! A direct solver for the contacts of one group of bodies and the arm: a primal-dual interior point method on the
//! speeds of all bodies and the arm's joints. Every step takes one sparse factorisation in blocks of six.
//!
//! Contacts are hard and obey Coulomb's law. Its cone for the speeds is shifted by the sliding speed as the steps go
//! on, so a sliding contact does not lift off. Rolling and torsion are smoothed limits that sharpen on the way.
pub type Six = [[f64; 6]; 6];
type T = [f64; 3];
const ZERO: Six = [[0.; 6]; 6];
/// No node: this side of a row does not move.
pub const FIXED: usize = usize::MAX;

/// Order of elimination and fill for a set of nodes joined in pairs; the last node (the arm) stays last.
pub struct Symbolic {
    place: Vec<usize>,
    /// Per column: start of its blocks; the first is the diagonal.
    start: Vec<usize>,
    rows: Vec<u32>,
    /// Per column and pair of its blocks below the diagonal: where the product goes.
    target: Vec<u32>,
    target_start: Vec<usize>,
}

impl Symbolic {
    pub fn new(n: usize, joined: &[(usize, usize)]) -> Symbolic {
        let words = n.div_ceil(64);
        let mut near = vec![vec![0u64; words]; n];
        for &(a, b) in joined {
            near[a][b / 64] |= 1 << (b % 64);
            near[b][a / 64] |= 1 << (a % 64);
        }
        let mut place = vec![usize::MAX; n];
        let mut columns: Vec<Vec<usize>> = Vec::with_capacity(n);
        for k in 0..n {
            // Fewest neighbours first.
            let next = (0..n)
                .filter(|&i| place[i] == usize::MAX && (i + 1 < n || k + 1 == n))
                .min_by_key(|&i| near[i].iter().map(|w| w.count_ones()).sum::<u32>())
                .unwrap();
            place[next] = k;
            let mine = std::mem::replace(&mut near[next], vec![0; words]);
            let around: Vec<usize> = (0..n).filter(|&i| mine[i / 64] >> (i % 64) & 1 == 1).collect();
            for &i in &around {
                for (w, m) in near[i].iter_mut().zip(&mine) {
                    *w |= m;
                }
                near[i][i / 64] &= !(1 << (i % 64));
                near[i][next / 64] &= !(1 << (next % 64));
            }
            columns.push(around);
        }
        let (mut start, mut rows) = (vec![0], Vec::new());
        for (k, c) in columns.iter().enumerate() {
            let mut c: Vec<u32> = c.iter().map(|&i| place[i] as u32).collect();
            c.sort_unstable();
            rows.push(k as u32);
            rows.extend(c);
            start.push(rows.len());
        }
        let mut s = Symbolic { place, start, rows, target: Vec::new(), target_start: vec![0] };
        for k in 0..n {
            let (first, end) = (s.start[k] + 1, s.start[k + 1]);
            for a in first..end {
                for b in a..end {
                    let t = s.find(s.rows[b] as usize, s.rows[a] as usize);
                    s.target.push(t as u32);
                }
            }
            s.target_start.push(s.target.len());
        }
        s
    }

    fn find(&self, row: usize, column: usize) -> usize {
        let r = self.start[column]..self.start[column + 1];
        r.start + self.rows[r].binary_search(&(row as u32)).unwrap()
    }

    pub fn blocks(&self) -> usize {
        self.rows.len()
    }

    /// Where the block of nodes a, b is kept, and whether it is kept as (b, a).
    pub fn at(&self, a: usize, b: usize) -> (usize, bool) {
        let (p, q) = (self.place[a], self.place[b]);
        if p >= q { (self.find(p, q), false) } else { (self.find(q, p), true) }
    }

    /// Cholesky factor in place, from the lower half; the diagonal of the factor is kept inverted.
    pub fn factor(&self, h: &mut [Six]) {
        for k in 0..self.start.len() - 1 {
            let (first, end) = (self.start[k], self.start[k + 1]);
            let l = cholesky(&mut h[first]);
            for b in &mut h[first + 1..end] {
                // b L^-T, row by row.
                for row in b.iter_mut() {
                    for j in 0..6 {
                        let mut x = row[j];
                        for m in 0..j {
                            x -= l[j][m] * row[m];
                        }
                        row[j] = x * l[j][j];
                    }
                }
            }
            let mut t = self.target_start[k];
            for a in first + 1..end {
                let turned: Six = std::array::from_fn(|i| std::array::from_fn(|j| h[a][j][i]));
                for b in a..end {
                    let left = h[b];
                    less_product(&mut h[self.target[t] as usize], &left, &turned);
                    t += 1;
                }
            }
        }
    }

    /// Position of a node in the order.
    pub fn place(&self, node: usize) -> usize {
        self.place[node]
    }

    pub fn solve(&self, h: &[Six], x: &mut [[f64; 6]]) {
        let n = self.start.len() - 1;
        for k in 0..n {
            let l = &h[self.start[k]];
            let mut y = x[k];
            for j in 0..6 {
                for m in 0..j {
                    y[j] -= l[j][m] * y[m];
                }
                y[j] *= l[j][j];
            }
            x[k] = y;
            for i in self.start[k] + 1..self.start[k + 1] {
                let to = &mut x[self.rows[i] as usize];
                for r in 0..6 {
                    to[r] -= dot6(&h[i][r], &y);
                }
            }
        }
        for k in (0..n).rev() {
            let mut y = x[k];
            for i in self.start[k] + 1..self.start[k + 1] {
                let from = &x[self.rows[i] as usize];
                for r in 0..6 {
                    for c in 0..6 {
                        y[c] = (-h[i][r][c]).mul_add(from[r], y[c]);
                    }
                }
            }
            let l = &h[self.start[k]];
            for j in (0..6).rev() {
                for m in j + 1..6 {
                    y[j] -= l[m][j] * y[m];
                }
                y[j] *= l[j][j];
            }
            x[k] = y;
        }
    }
}

pub fn cholesky(a: &mut Six) -> Six {
    for j in 0..6 {
        let mut d = a[j][j];
        for m in 0..j {
            d -= a[j][m] * a[j][m];
        }
        let inverse = 1. / d.max(1e-300).sqrt();
        a[j][j] = inverse;
        for i in j + 1..6 {
            let mut x = a[i][j];
            for m in 0..j {
                x -= a[i][m] * a[j][m];
            }
            a[i][j] = x * inverse;
        }
    }
    *a
}

/// c -= a b, with b given by rows.
#[inline(always)]
fn less_product(c: &mut Six, a: &Six, b: &Six) {
    for i in 0..6 {
        let mut row = c[i];
        for m in 0..6 {
            let x = -a[i][m];
            for j in 0..6 {
                row[j] = x.mul_add(b[m][j], row[j]);
            }
        }
        c[i] = row;
    }
}

#[inline(always)]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let even = a[4].mul_add(b[4], a[2].mul_add(b[2], a[0] * b[0]));
    let odd = a[5].mul_add(b[5], a[3].mul_add(b[3], a[1] * b[1]));
    even + odd
}
#[inline(always)]
fn dot(a: &T, b: &T) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}
#[inline(always)]
fn cross(a: &T, b: &T) -> T {
    [a[1].mul_add(b[2], -(a[2] * b[1])), a[2].mul_add(b[0], -(a[0] * b[2])), a[0].mul_add(b[1], -(a[1] * b[0]))]
}
/// a x + b y + c z.
#[inline(always)]
fn sum(m: &[T; 3], x: &T) -> T {
    std::array::from_fn(|k| m[2][k].mul_add(x[2], m[1][k].mul_add(x[1], m[0][k] * x[0])))
}
#[inline(always)]
fn times3(m: &[T; 3], x: &T) -> T {
    [dot(&m[0], x), dot(&m[1], x), dot(&m[2], x)]
}
pub fn times(m: &Six, x: &[f64; 6]) -> [f64; 6] {
    std::array::from_fn(|i| dot6(&m[i], x))
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Law {
    /// Normal without pull, friction inside `mu` times it.
    Contact,
    /// About the normal within 5 times, across it within `mu` times the impulse of row `of`, which stands before it.
    Torsion { of: usize },
    /// Across the normal within `mu`.
    Rolling,
}

/// How the three speeds of a row follow from those of its nodes.
#[derive(Clone)]
pub enum Shape {
    /// Of a point of the second node against the first, along a frame; `arms` lead there from the centres.
    Point { frame: [T; 3], arms: [T; 2] },
    /// Of the second node's spin against the first, along a frame.
    Turn { frame: [T; 3] },
    /// Anything: weights for both nodes.
    Map(Box<[[[f64; 6]; 3]; 2]>),
}

#[derive(Clone)]
pub struct Row {
    /// One of them may be FIXED.
    pub node: [usize; 2],
    pub shape: Shape,
    /// Added to the first speed.
    pub bias: f64,
    pub mu: f64,
    pub law: Law,
    pub impulse: T,
}

impl Row {
    /// The speeds, or only the first where the others do not matter.
    #[inline(always)]
    fn speeds(&self, u: &[[f64; 6]], one: bool) -> T {
        const STILL: [f64; 6] = [0.; 6];
        let [a, b] = self.node.map(|n| if n == FIXED { &STILL } else { &u[n] });
        match &self.shape {
            Shape::Point { frame, arms } => {
                let at = |x: &[f64; 6], r: &T| { let c = cross(&[x[3], x[4], x[5]], r); [x[0] + c[0], x[1] + c[1], x[2] + c[2]] };
                let (p, q) = (at(a, &arms[0]), at(b, &arms[1]));
                let v = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                if one { [dot(&frame[0], &v), 0., 0.] } else { times3(frame, &v) }
            }
            Shape::Turn { frame } => times3(frame, &[b[3] - a[3], b[4] - a[4], b[5] - a[5]]),
            Shape::Map(map) => std::array::from_fn(|k| dot6(&map[0][k], a) + dot6(&map[1][k], b)),
        }
    }

    /// Add what an impulse does to its nodes.
    #[inline(always)]
    fn push(&self, p: &T, g: &mut [[f64; 6]]) {
        let [a, b] = self.node;
        match &self.shape {
            Shape::Point { frame, arms } => {
                let p = sum(frame, p);
                for (n, r, sign) in [(a, &arms[0], -1.), (b, &arms[1], 1.)] {
                    if n != FIXED {
                        let t = cross(r, &p);
                        let g = &mut g[n];
                        for k in 0..3 {
                            g[k] = p[k].mul_add(sign, g[k]);
                            g[k + 3] = t[k].mul_add(sign, g[k + 3]);
                        }
                    }
                }
            }
            Shape::Turn { frame } => {
                let p = sum(frame, p);
                for (n, sign) in [(a, -1.), (b, 1.)] {
                    if n != FIXED {
                        (0..3).for_each(|k| g[n][k + 3] += sign * p[k]);
                    }
                }
            }
            Shape::Map(map) => {
                for (n, m) in [(a, &map[0]), (b, &map[1])] {
                    if n != FIXED {
                        let g = &mut g[n];
                        *g = std::array::from_fn(|j| m[2][j].mul_add(p[2], m[1][j].mul_add(p[1], m[0][j].mul_add(p[0], g[j]))));
                    }
                }
            }
        }
    }
}

impl Shape {
    /// Weights of one side's speeds.
    pub fn weights(&self, side: usize) -> [[f64; 6]; 3] {
        let sign = if side == 0 { -1. } else { 1. };
        match self {
            Shape::Point { frame, arms } => frame.map(|f| { let t = cross(&arms[side], &f); [sign * f[0], sign * f[1], sign * f[2], sign * t[0], sign * t[1], sign * t[2]] }),
            Shape::Turn { frame } => frame.map(|f| [0., 0., 0., sign * f[0], sign * f[1], sign * f[2]]),
            Shape::Map(map) => map[side],
        }
    }
}

/// Where the blocks of a row are: those of its first node, of its second, and the one between them.
#[derive(Clone, Copy)]
struct Place {
    own: [usize; 2],
    between: (usize, bool),
}

/// Add map' w map to the blocks of a row's nodes, w symmetric; on the diagonal only the lower half counts.
#[inline(always)]
fn add(h: &mut [Six], r: &Row, at: &Place, w: &[T; 3]) {
    match &r.shape {
        Shape::Point { frame, arms } => {
            let wf: [T; 3] = std::array::from_fn(|i| sum(frame, &w[i]));
            // In space: k = frame' w frame; q, k times (spin -> speed of the point); s, both sides.
            let k: [T; 3] = std::array::from_fn(|i| std::array::from_fn(|j| frame[2][i].mul_add(wf[2][j], frame[1][i].mul_add(wf[1][j], frame[0][i] * wf[0][j]))));
            let q: [[T; 3]; 2] = std::array::from_fn(|e| std::array::from_fn(|i| cross(&arms[e], &k[i])));
            let lever = |e: usize, q: &[T; 3]| -> [T; 3] {
                let r = &arms[e];
                [
                    std::array::from_fn(|j| r[1].mul_add(q[2][j], -(r[2] * q[1][j]))),
                    std::array::from_fn(|j| r[2].mul_add(q[0][j], -(r[0] * q[2][j]))),
                    std::array::from_fn(|j| r[0].mul_add(q[1][j], -(r[1] * q[0][j]))),
                ]
            };
            for e in 0..2 {
                if r.node[e] != FIXED {
                    let s = lever(e, &q[e]);
                    let b = &mut h[at.own[e]];
                    for i in 0..3 {
                        for j in 0..3 {
                            b[i][j] += k[i][j];
                            b[i + 3][j] += q[e][j][i];
                            b[i + 3][j + 3] += s[i][j];
                        }
                    }
                }
            }
            if r.node[0] != FIXED && r.node[1] != FIXED {
                let (row, column) = if at.between.1 { (1, 0) } else { (0, 1) };
                let s = lever(row, &q[column]);
                let b = &mut h[at.between.0];
                for i in 0..3 {
                    for j in 0..3 {
                        b[i][j] -= k[i][j];
                        b[i][j + 3] -= q[column][i][j];
                        b[i + 3][j] -= q[row][j][i];
                        b[i + 3][j + 3] -= s[i][j];
                    }
                }
            }
        }
        Shape::Turn { frame } => {
            let wf: [T; 3] = std::array::from_fn(|i| sum(frame, &w[i]));
            let k: [T; 3] = std::array::from_fn(|i| std::array::from_fn(|j| frame[2][i].mul_add(wf[2][j], frame[1][i].mul_add(wf[1][j], frame[0][i] * wf[0][j]))));
            let mut put = |to: usize, sign: f64| (0..3).for_each(|i| (0..3).for_each(|j| h[to][i + 3][j + 3] += sign * k[i][j]));
            (0..2).filter(|&e| r.node[e] != FIXED).for_each(|e| put(at.own[e], 1.));
            if r.node[0] != FIXED && r.node[1] != FIXED {
                put(at.between.0, -1.);
            }
        }
        Shape::Map(map) => {
            let right: [[[f64; 6]; 3]; 2] = std::array::from_fn(|e| std::array::from_fn(|a| std::array::from_fn(|j| w[a][0].mul_add(map[e][0][j], w[a][1].mul_add(map[e][1][j], w[a][2] * map[e][2][j])))));
            let mut put = |to: usize, left: &[[f64; 6]; 3], right: &[[f64; 6]; 3]| {
                for i in 0..6 {
                    for j in 0..6 {
                        h[to][i][j] += left[0][i].mul_add(right[0][j], left[1][i].mul_add(right[1][j], left[2][i] * right[2][j]));
                    }
                }
            };
            (0..2).filter(|&e| r.node[e] != FIXED).for_each(|e| put(at.own[e], &map[e], &right[e]));
            if r.node[0] != FIXED && r.node[1] != FIXED {
                if at.between.1 { put(at.between.0, &map[1], &right[0]) } else { put(at.between.0, &map[0], &right[1]) }
            }
        }
    }
}

/// The same for the first speed alone.
#[inline(always)]
fn add_one(h: &mut [Six], r: &Row, at: &Place, w: f64) {
    let m: [[f64; 6]; 2] = match &r.shape {
        Shape::Point { frame, arms } => std::array::from_fn(|e| {
            let (f, t, s) = (&frame[0], cross(&arms[e], &frame[0]), if e == 0 { -1. } else { 1. });
            [s * f[0], s * f[1], s * f[2], s * t[0], s * t[1], s * t[2]]
        }),
        _ => [r.shape.weights(0)[0], r.shape.weights(1)[0]],
    };
    let mut put = |to: usize, left: &[f64; 6], right: &[f64; 6]| {
        let block = &mut h[to];
        for i in 0..6 {
            let a = w * left[i];
            for j in 0..6 {
                block[i][j] = a.mul_add(right[j], block[i][j]);
            }
        }
    };
    (0..2).filter(|&e| r.node[e] != FIXED).for_each(|e| put(at.own[e], &m[e], &m[e]));
    if r.node[0] != FIXED && r.node[1] != FIXED {
        if at.between.1 { put(at.between.0, &m[1], &m[0]) } else { put(at.between.0, &m[0], &m[1]) }
    }
}

pub struct Problem {
    /// Inverse of each node's mass block, and the block.
    pub inverse: Vec<Six>,
    pub mass: Vec<Six>,
    /// Speeds without any of the rows' impulses.
    pub free: Vec<[f64; 6]>,
    pub rows: Vec<Row>,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub steps: usize,
    /// Mean product of impulse and speed per contact at which to stop.
    pub gap: f64,
    /// How far from the edges of the cones to begin, relative to the mean impulse and to `speed`.
    pub start: f64,
    pub speed: f64,
}

// Products and steps in a cone: first component at least the length of the others.
#[inline(always)]
fn det(a: &T) -> f64 {
    a[0] * a[0] - a[1] * a[1] - a[2] * a[2]
}
#[inline(always)]
fn mul(a: &T, b: &T) -> T {
    [dot(a, b), a[0] * b[1] + b[0] * a[1], a[0] * b[2] + b[0] * a[2]]
}
/// x with a x = b in that product.
#[inline(always)]
fn div(a: &T, b: &T) -> T {
    let x = (a[0] * b[0] - a[1] * b[1] - a[2] * b[2]) / det(a);
    let i = 1. / a[0];
    [x, (b[1] - x * a[1]) * i, (b[2] - x * a[2]) * i]
}
/// The smaller of `t` and the largest step that keeps x + t d in the cone.
#[inline(always)]
fn reach(x: &T, d: &T, t: f64) -> f64 {
    let end: T = std::array::from_fn(|k| d[k].mul_add(t, x[k]));
    if end[0] > 0. && det(&end) > 0. {
        return t;
    }
    let (a, b, c) = (det(d), x[0] * d[0] - x[1] * d[1] - x[2] * d[2], det(x).max(0.));
    let mut t = t;
    let disc = b * b - a * c;
    if disc >= 0. {
        let q = disc.sqrt();
        let (r1, r2) = if b >= 0. { (-c / (b + q), (-b - q) / a) } else { ((-b + q) / a, c / (-b + q)) };
        for r in [r1, r2] {
            if r > 0. && r.is_finite() {
                t = t.min(r);
            }
        }
    }
    if d[0] < 0. { t.min(-x[0] / d[0]) } else { t }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Ball,
    /// A contact without friction.
    Bare,
    Cone,
}

impl Problem {
    /// Speeds that these impulses cause.
    pub fn result(&self, impulses: impl Iterator<Item = T>) -> Vec<[f64; 6]> {
        let mut g = vec![[0.; 6]; self.free.len()];
        self.rows.iter().zip(impulses).for_each(|(r, p)| r.push(&p, &mut g));
        g.iter().zip(&self.inverse).zip(&self.free).map(|((g, i), f)| {
            let d = times(i, g);
            std::array::from_fn(|k| f[k] + d[k])
        }).collect()
    }

    /// Per row, normal and across: 1 / (speed per unit impulse).
    fn weight(&self) -> Vec<[f64; 2]> {
        self.rows.iter().map(|r| {
            let mut k = [0.; 3];
            for e in (0..2).filter(|&e| r.node[e] != FIXED) {
                for (k, m) in k.iter_mut().zip(&r.shape.weights(e)) {
                    *k += dot6(m, &times(&self.inverse[r.node[e]], m));
                }
            }
            let w = |x: f64| if x > 0. { 1. / x } else { 0. };
            [w(k[0]), w(k[1].max(k[2]))]
        }).collect()
    }

    pub fn joined(&self) -> Vec<(usize, usize)> {
        let mut j: Vec<_> = self.rows.iter().filter(|r| !r.node.contains(&FIXED)).map(|r| (r.node[0].min(r.node[1]), r.node[0].max(r.node[1]))).collect();
        j.dedup();
        j.sort_unstable();
        j.dedup();
        j
    }

    /// Impulses that obey the laws, from those the rows carry: hard contacts, each one's impulse and speed kept inside
    /// their cones and led to where they exclude each other. None if it did not get there.
    pub fn solve(&self, o: &Options, order: &Symbolic) -> Option<Vec<T>> {
        let (n, m) = (self.free.len(), self.rows.len());
        let rows = &self.rows;
        let kind: Vec<Kind> = rows.iter().map(|r| if r.law != Law::Contact { Kind::Ball } else if r.mu > 0. { Kind::Cone } else { Kind::Bare }).collect();
        let over: Vec<f64> = rows.iter().map(|r| if r.mu > 0. { 1. / r.mu } else { 0. }).collect();
        let places: Vec<Place> = rows.iter().map(|r| {
            let own = r.node.map(|a| if a == FIXED { 0 } else { order.at(a, a).0 });
            Place { own, between: if r.node.contains(&FIXED) { (0, false) } else { order.at(r.node[0], r.node[1]) } }
        }).collect();
        let own: Vec<usize> = (0..n).map(|i| order.at(i, i).0).collect();
        let weight = self.weight();
        let cones = kind.iter().filter(|k| **k != Kind::Ball).count().max(1) as f64;
        let size = (rows.iter().zip(&kind).filter(|(_, k)| **k != Kind::Ball).map(|(r, _)| r.impulse[0].abs()).sum::<f64>() / cones).max(1.);
        // Impulse and speed of a contact with friction in units of the cone: first component of the impulse times mu,
        // of the speed over mu.
        let speeds = |i: usize, u: &[[f64; 6]], bias: bool| -> T {
            let mut s = rows[i].speeds(u, kind[i] == Kind::Bare);
            if bias {
                s[0] += rows[i].bias;
            }
            if kind[i] == Kind::Cone {
                s[0] *= over[i];
            }
            s
        };
        let real = |i: usize, x: &T| -> T { if kind[i] == Kind::Cone { [x[0] * over[i], x[1], x[2]] } else { *x } };
        let mut u = self.result(rows.iter().map(|r| r.impulse));
        let mut g: Vec<T> = (0..m).map(|i| speeds(i, &u, true)).collect();
        let (mut x, mut z) = (vec![[0.; 3]; m], vec![[0.; 3]; m]);
        for i in 0..m {
            let w = &rows[i].impulse;
            match kind[i] {
                Kind::Cone => {
                    let side = w[1].hypot(w[2]);
                    x[i] = [(w[0] * rows[i].mu).max(side) + o.start * size, w[1], w[2]];
                    let slip = g[i][1].hypot(g[i][2]);
                    z[i] = [(g[i][0] + slip).max(slip) + o.start * o.speed, g[i][1], g[i][2]];
                }
                Kind::Bare => {
                    x[i][0] = w[0].max(0.) + o.start * size;
                    z[i][0] = g[i][0].max(0.) + o.start * o.speed;
                }
                Kind::Ball => {}
            }
        }
        let mut h = vec![ZERO; order.blocks()];
        // Per row: what the speed misses to its cone; the scaling between impulse and speed, its square, and the scaled
        // point both have in common.
        let (mut miss, mut lamb) = (vec![[0.; 3]; m], vec![[0.; 3]; m]);
        let (mut scale, mut square) = (vec![[[0.; 3]; 3]; m], vec![[[0.; 3]; 3]; m]);
        let (mut aim, mut dg) = (vec![[0.; 3]; m], vec![[0.; 3]; m]);
        let (mut dx, mut dz) = (vec![[0.; 3]; m], vec![[0.; 3]; m]);
        let (mut force, mut du) = (vec![[0.; 6]; n], vec![[0.; 6]; n]);
        let mut gap = f64::INFINITY;
        for step in 0..=o.steps {
            gap = (0..m).map(|i| match kind[i] { Kind::Cone => dot(&x[i], &z[i]), Kind::Bare => x[i][0] * z[i][0], Kind::Ball => 0. }).sum::<f64>() / cones;
            let last = step == o.steps || gap < o.gap;
            force.iter_mut().for_each(|f| *f = [0.; 6]);
            h.iter_mut().for_each(|b| *b = ZERO);
            for i in 0..n {
                h[own[i]] = self.mass[i];
            }
            for i in 0..m {
                let r = &rows[i];
                match kind[i] {
                    Kind::Cone if !last => {
                        let slip = g[i][1].hypot(g[i][2]);
                        miss[i] = [g[i][0] + slip - z[i][0], g[i][1] - z[i][1], g[i][2] - z[i][2]];
                        let (dx, dz) = (det(&x[i]).max(1e-300).sqrt(), det(&z[i]).max(1e-300).sqrt());
                        let (p, q) = (1. / dx, 1. / dz);
                        let (a, b) = (x[i].map(|v| v * p), z[i].map(|v| v * q));
                        let c = 0.5 / (0.5 * (1. + dot(&a, &b))).sqrt();
                        let w = [(a[0] + b[0]) * c, (a[1] - b[1]) * c, (a[2] - b[2]) * c];
                        let (eta2, q) = (dx * q, 1. / (1. + w[0]));
                        let eta = eta2.sqrt();
                        scale[i] = [[w[0], w[1], w[2]], [w[1], 1. + w[1] * w[1] * q, w[1] * w[2] * q], [w[2], w[1] * w[2] * q, 1. + w[2] * w[2] * q]].map(|r| r.map(|v| v * eta));
                        lamb[i] = times3(&scale[i], &z[i]);
                        // The square of the scaling is eta^2 (2 w w' - J).
                        let k = [[2. * w[0] * w[0] - 1., 2. * w[0] * w[1], 2. * w[0] * w[2]], [2. * w[0] * w[1], 2. * w[1] * w[1] + 1., 2. * w[1] * w[2]], [2. * w[0] * w[2], 2. * w[1] * w[2], 2. * w[2] * w[2] + 1.]].map(|r| r.map(|v| v * eta2));
                        square[i] = k;
                        r.push(&real(i, &x[i]), &mut force);
                        // A contact that is all but open holds nothing.
                        if k[0][0] > 1e-5 * weight[i][0] || k[1][1] + k[2][2] > 1e-5 * weight[i][1] {
                            let o = over[i];
                            add(&mut h, r, &places[i], &[[k[0][0] * o * o, k[0][1] * o, k[0][2] * o], [k[1][0] * o, k[1][1], k[1][2]], [k[2][0] * o, k[2][1], k[2][2]]]);
                        }
                    }
                    Kind::Bare if !last => {
                        miss[i][0] = g[i][0] - z[i][0];
                        let k = x[i][0] / z[i][0];
                        square[i][0][0] = k;
                        r.push(&x[i], &mut force);
                        if k > 1e-5 * weight[i][0] {
                            add_one(&mut h, r, &places[i], k);
                        }
                    }
                    Kind::Ball => {
                        // Impulse: limit times s / sqrt(s^2 + e^2), e shrinking with the gap.
                        let (radius, axial) = match r.law {
                            Law::Torsion { of } => { let load = x[of][0] * over[of]; (r.mu * load, 5. * load) }
                            _ => (r.mu, 0.),
                        };
                        let e = |limit: f64, w: f64| (limit / w).max(1e-9) * (0.03 + gap.min(1.));
                        let mut w = [[0.; 3]; 3];
                        x[i] = [0.; 3];
                        if radius > 0. && weight[i][1] > 0. {
                            let e = e(radius, weight[i][1]);
                            let q = 1. / (g[i][1] * g[i][1] + g[i][2] * g[i][2] + e * e).sqrt();
                            let (a, b, c) = (g[i][1] * q, g[i][2] * q, radius * q);
                            x[i] = [0., -radius * a, -radius * b];
                            w[1] = [0., c * (1. - a * a), -c * a * b];
                            w[2] = [0., -c * a * b, c * (1. - b * b)];
                        }
                        if axial > 0. && weight[i][0] > 0. {
                            let e = e(axial, weight[i][0]);
                            let q = 1. / (g[i][0] * g[i][0] + e * e).sqrt();
                            x[i][0] = -axial * g[i][0] * q;
                            w[0][0] = axial * q * (1. - (g[i][0] * q).powi(2));
                        }
                        if !last && (radius > 0. || axial > 0.) {
                            r.push(&x[i], &mut force);
                            add(&mut h, r, &places[i], &w);
                        }
                    }
                    _ => {}
                }
            }
            if last {
                break;
            }
            // Imbalance of the bodies.
            for i in 0..n {
                let q = times(&self.mass[i], &std::array::from_fn(|k| u[i][k] - self.free[i][k]));
                (0..6).for_each(|k| force[i][k] -= q[k]);
            }
            order.factor(&mut h);
            // First the pure step to zero, which tells how far to aim (Mehrotra), then the step itself.
            let mut sigma = 0.;
            let mut length = 0.;
            for pass in 0..2 {
                let mut pull = force.clone();
                for i in 0..m {
                    match kind[i] {
                        Kind::Cone => {
                            aim[i] = if pass == 0 {
                                x[i].map(|v| -v)
                            } else {
                                let wz = times3(&scale[i], &dz[i]);
                                let wx = [-lamb[i][0] - wz[0], -lamb[i][1] - wz[1], -lamb[i][2] - wz[2]];
                                let (p, q) = (mul(&lamb[i], &lamb[i]), mul(&wx, &wz));
                                times3(&scale[i], &div(&lamb[i], &[sigma * gap - p[0] - q[0], -p[1] - q[1], -p[2] - q[2]]))
                            };
                            let q = times3(&square[i], &miss[i]);
                            rows[i].push(&[(aim[i][0] - q[0]) * over[i], aim[i][1] - q[1], aim[i][2] - q[2]], &mut pull);
                        }
                        Kind::Bare => {
                            aim[i][0] = if pass == 0 { -x[i][0] } else { (sigma * gap - dx[i][0] * dz[i][0]) / z[i][0] - x[i][0] };
                            rows[i].push(&[aim[i][0] - square[i][0][0] * miss[i][0], 0., 0.], &mut pull);
                        }
                        Kind::Ball => {}
                    }
                }
                let mut y = vec![[0.; 6]; n];
                (0..n).for_each(|i| y[order.place[i]] = pull[i]);
                order.solve(&h, &mut y);
                (0..n).for_each(|i| du[i] = y[order.place[i]]);
                let mut t = 1. / 0.99;
                for i in 0..m {
                    dg[i] = speeds(i, &du, false);
                    match kind[i] {
                        Kind::Cone => {
                            dz[i] = std::array::from_fn(|k| dg[i][k] + miss[i][k]);
                            let q = times3(&square[i], &dz[i]);
                            dx[i] = std::array::from_fn(|k| aim[i][k] - q[k]);
                            t = reach(&z[i], &dz[i], reach(&x[i], &dx[i], t));
                        }
                        Kind::Bare => {
                            dz[i][0] = dg[i][0] + miss[i][0];
                            dx[i][0] = aim[i][0] - square[i][0][0] * dz[i][0];
                            for (v, d) in [(x[i][0], dx[i][0]), (z[i][0], dz[i][0])] {
                                if t * d < -v {
                                    t = -v / d;
                                }
                            }
                        }
                        Kind::Ball => {}
                    }
                }
                if pass == 0 { sigma = (1. - t.min(1.)).powi(3) } else { length = (0.99 * t).min(1.) }
            }
            for i in 0..n {
                (0..6).for_each(|k| u[i][k] += length * du[i][k]);
            }
            for i in 0..m {
                for k in 0..3 {
                    g[i][k] += length * dg[i][k];
                    x[i][k] += length * dx[i][k];
                    z[i][k] += length * dz[i][k];
                }
            }
        }
        // The speeds that the impulses give must be those it worked with.
        let good = |a: &[f64; 6], b: &[f64; 6]| (0..3).all(|k| (a[k] - b[k]).abs() < o.speed);
        let found: Vec<T> = (0..m).map(|i| real(i, &x[i])).collect();
        (gap.is_finite() && self.result(found.iter().copied()).iter().zip(&u).take(n - 1).all(|(a, b)| good(a, b))).then_some(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UP: [T; 3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]];
    const USUAL: Options = Options { steps: 40, gap: 1e-9, start: 1., speed: 1e-3 };

    fn diagonal(d: [f64; 6]) -> Six {
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] } else { 0. }))
    }

    /// A block of mass 1 on four corners, and an arm of mass 5 that moves up and down above it.
    fn block(free: [f64; 6], arm: f64) -> Problem {
        let (block, hand) = ([1., 1., 1., 40., 40., 60.], [5.; 6]);
        let corner = |x: f64, y: f64| Row {
            node: [FIXED, 0], shape: Shape::Point { frame: UP, arms: [[x, y, 0.], [x, y, -5.]] },
            bias: 0., mu: 0.5, law: Law::Contact, impulse: [0.; 3],
        };
        let mut rows = vec![corner(-10., -10.), corner(10., -10.), corner(-10., 10.), corner(10., 10.)];
        let mut touch = [[[0.; 6]; 3]; 2];
        for k in 0..3 {
            touch[0][k] = Shape::Point { frame: UP, arms: [[0., 0., 5.], [0.; 3]] }.weights(0)[k];
        }
        touch[1][0][0] = 1.;
        rows.push(Row { node: [0, 1], shape: Shape::Map(Box::new(touch)), bias: 0., mu: 0.5, law: Law::Contact, impulse: [0.; 3] });
        Problem { inverse: vec![diagonal(block.map(|m| 1. / m)), diagonal(hand.map(|m| 1. / m))], mass: vec![diagonal(block), diagonal(hand)], free: vec![free, [arm, 0., 0., 0., 0., 0.]], rows }
    }

    fn solved(p: &Problem) -> (Vec<T>, Vec<[f64; 6]>) {
        let x = p.solve(&USUAL, &Symbolic::new(p.free.len(), &p.joined())).unwrap();
        let u = p.result(x.iter().copied());
        (x, u)
    }

    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-3, "{a} instead of {b}");
    }

    #[test]
    fn factorisation_solves_a_chain_and_a_ring() {
        for joined in [vec![(0, 1), (1, 2), (2, 3), (3, 4)], vec![(0, 1), (1, 2), (2, 3), (0, 3), (3, 4), (1, 4)]] {
            let s = Symbolic::new(5, &joined);
            let mut h = vec![ZERO; s.blocks()];
            let mut full = [[0.; 30]; 30];
            for a in 0..5 {
                h[s.at(a, a).0] = diagonal([9., 10., 11., 12., 13., 14.]);
                (0..6).for_each(|i| full[6 * a + i][6 * a + i] = 9. + i as f64);
            }
            for &(a, b) in &joined {
                let (place, turned) = s.at(a, b);
                for i in 0..6 {
                    for j in 0..6 {
                        let x = ((i * 7 + j * 3 + a) % 5) as f64 * 0.1 - 0.2;
                        if turned { h[place][j][i] = x } else { h[place][i][j] = x }
                        full[6 * a + i][6 * b + j] = x;
                        full[6 * b + j][6 * a + i] = x;
                    }
                }
            }
            let want: Vec<[f64; 6]> = (0..5).map(|a| std::array::from_fn(|i| (a * 6 + i) as f64 - 11.)).collect();
            let mut x = vec![[0.; 6]; 5];
            for a in 0..5 {
                x[s.place[a]] = std::array::from_fn(|i| (0..30).map(|j| full[6 * a + i][j] * want[j / 6][j % 6]).sum());
            }
            s.factor(&mut h);
            s.solve(&h, &mut x);
            for a in 0..5 {
                (0..6).for_each(|i| assert!((x[s.place[a]][i] - want[a][i]).abs() < 1e-9));
            }
        }
    }

    #[test]
    fn a_falling_block_is_stopped_and_a_rising_one_let_go() {
        let (x, u) = solved(&block([0., 0., -20., 0., 0., 0.], 5.));
        near(x[..4].iter().map(|x| x[0]).sum(), 20.);
        u[0].iter().for_each(|v| near(*v, 0.));
        let (x, u) = solved(&block([0., 0., 20., 0., 0., 0.], 100.));
        x.iter().for_each(|x| near(x[0], 0.));
        near(u[0][2], 20.);
    }

    #[test]
    fn a_sliding_block_loses_half_its_weight_in_speed_and_does_not_lift_off() {
        let (x, u) = solved(&block([50., 0., -20., 0., 0., 0.], 5.));
        near(u[0][0], 40.);
        near(u[0][2], 0.);
        for x in &x[..4] {
            assert!(x[0] >= 0. && x[1].hypot(x[2]) <= 0.5 * x[0] + 1e-3);
        }
        // Slower than friction can stop, it sticks.
        let (_, u) = solved(&block([5., 0., -20., 0., 0., 0.], 5.));
        near(u[0][0], 0.);
    }

    #[test]
    fn an_arm_pressing_on_a_block_is_carried_by_the_table() {
        let (x, u) = solved(&block([0.; 6], -10.));
        near(x[4][0], 50.);
        near(x[..4].iter().map(|x| x[0]).sum(), 50.);
        near(u[0][2], 0.);
        near(u[1][0], 0.);
    }

    #[test]
    fn a_step_reaches_the_edge_of_the_cone_and_no_farther() {
        near(reach(&[1., 0., 0.], &[0., 1., 0.], 5.), 1.);
        near(reach(&[1., 0., 0.], &[-1., 0., 0.], 5.), 1.);
        near(reach(&[1., 0., 0.], &[1., 0.5, 0.], 5.), 5.);
        near(reach(&[2., 0., 0.], &[-0.5, 0.5, 0.], 5.), 2.);
    }
}
