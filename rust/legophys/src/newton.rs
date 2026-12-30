//! A direct solver for one contact problem: Newton steps on the speeds of all bodies and the arm's joints, each with one
//! sparse factorisation in blocks of six.
//!
//! Every row (contact, torsion, rolling) pushes back like a stiff damper around the impulse it carried before, cut off by
//! its law: no pull, friction inside the circle. For given circle radii that is a convex problem. The radii follow the
//! normal impulses from step to step, so a sliding contact does not lift off as it would with a cone.
pub type Six = [[f64; 6]; 6];
const ZERO: Six = [[0.; 6]; 6];

/// Order of elimination and fill for a set of nodes joined in pairs; the last node (the arm) stays last.
pub struct Symbolic {
    /// Place of each node in the order.
    pub place: Vec<usize>,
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
            if a != b {
                near[a][b / 64] |= 1 << (b % 64);
                near[b][a / 64] |= 1 << (a % 64);
            }
        }
        let list = |x: &[u64]| -> Vec<usize> { (0..n).filter(|&i| x[i / 64] >> (i % 64) & 1 == 1).collect() };
        let mut place = vec![usize::MAX; n];
        let mut columns: Vec<Vec<usize>> = Vec::with_capacity(n);
        for k in 0..n {
            // Fewest neighbours first.
            let next = (0..n)
                .filter(|&i| place[i] == usize::MAX && (i + 1 < n || k + 1 == n))
                .min_by_key(|&i| near[i].iter().map(|w| w.count_ones()).sum::<u32>())
                .unwrap();
            place[next] = k;
            let mine = std::mem::take(&mut near[next]);
            let around = list(&mine);
            for &i in &around {
                for w in 0..words {
                    near[i][w] |= mine[w];
                }
                near[i][i / 64] &= !(1 << (i % 64));
                near[i][next / 64] &= !(1 << (next % 64));
            }
            near[next] = vec![0; words];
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
            let below = s.start[k] + 1..s.start[k + 1];
            for a in below.clone() {
                for b in a..below.end {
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

    /// Cholesky factor in place; the diagonal of the factor is kept inverted.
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
                let mut turned = ZERO;
                for i in 0..6 {
                    for j in 0..6 {
                        turned[j][i] = h[a][i][j];
                    }
                }
                for b in a..end {
                    let left = h[b];
                    less_product(&mut h[self.target[t] as usize], &left, &turned);
                    t += 1;
                }
            }
        }
    }

    /// Factor of a matrix that is not symmetric; `up` holds the blocks above the diagonal, transposed, in the same places.
    pub fn factor_both(&self, h: &mut [Six], up: &mut [Six]) {
        for k in 0..self.start.len() - 1 {
            let (first, end) = (self.start[k], self.start[k + 1]);
            // Diagonal block: unit lower factor below, upper factor above, its diagonal inverted.
            let d = &mut h[first];
            for j in 0..6 {
                d[j][j] = 1. / d[j][j];
                for i in j + 1..6 {
                    let x = d[i][j] * d[j][j];
                    d[i][j] = x;
                    for m in j + 1..6 {
                        d[i][m] -= x * d[j][m];
                    }
                }
            }
            let d = *d;
            for b in &mut h[first + 1..end] {
                for row in b.iter_mut() {
                    for j in 0..6 {
                        let mut x = row[j];
                        for m in 0..j {
                            x -= d[m][j] * row[m];
                        }
                        row[j] = x * d[j][j];
                    }
                }
            }
            for b in &mut up[first + 1..end] {
                for row in b.iter_mut() {
                    for j in 1..6 {
                        let mut x = row[j];
                        for m in 0..j {
                            x -= d[j][m] * row[m];
                        }
                        row[j] = x;
                    }
                }
            }
            let mut t = self.target_start[k];
            for a in first + 1..end {
                let (low, high) = (turn(&h[a]), turn(&up[a]));
                for b in a..end {
                    let to = self.target[t] as usize;
                    let left = h[b];
                    less_product(&mut h[to], &left, &high);
                    if b > a {
                        let left = up[b];
                        less_product(&mut up[to], &left, &low);
                    }
                    t += 1;
                }
            }
        }
    }

    pub fn solve_both(&self, h: &[Six], up: &[Six], x: &mut [[f64; 6]]) {
        let n = self.start.len() - 1;
        for k in 0..n {
            let d = &h[self.start[k]];
            let mut y = x[k];
            for j in 1..6 {
                for m in 0..j {
                    y[j] -= d[j][m] * y[m];
                }
            }
            x[k] = y;
            for i in self.start[k] + 1..self.start[k + 1] {
                let to = &mut x[self.rows[i] as usize];
                for r in 0..6 {
                    for c in 0..6 {
                        to[r] -= h[i][r][c] * y[c];
                    }
                }
            }
        }
        for k in (0..n).rev() {
            let mut y = x[k];
            for i in self.start[k] + 1..self.start[k + 1] {
                let from = &x[self.rows[i] as usize];
                for r in 0..6 {
                    for c in 0..6 {
                        y[c] -= up[i][r][c] * from[r];
                    }
                }
            }
            let d = &h[self.start[k]];
            for j in (0..6).rev() {
                for m in j + 1..6 {
                    y[j] -= d[j][m] * y[m];
                }
                y[j] *= d[j][j];
            }
            x[k] = y;
        }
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
                    for c in 0..6 {
                        to[r] -= h[i][r][c] * y[c];
                    }
                }
            }
        }
        for k in (0..n).rev() {
            let mut y = x[k];
            for i in self.start[k] + 1..self.start[k + 1] {
                let from = &x[self.rows[i] as usize];
                for r in 0..6 {
                    for c in 0..6 {
                        y[c] -= h[i][r][c] * from[r];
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

fn turn(a: &Six) -> Six {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn cholesky(a: &mut Six) -> Six {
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

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Law {
    /// Normal without pull, friction inside `mu` times it.
    Contact,
    /// About the normal within 5 times, across it within `mu` times the impulse of row `of`.
    Torsion { of: usize },
    /// Across the normal within `mu`.
    Rolling,
}

/// Three speeds, each a sum over one or two nodes, and the impulses along them.
#[derive(Clone)]
pub struct Row {
    pub node: [usize; 2],
    /// Nodes that count: the first `nodes` of them.
    pub nodes: usize,
    pub map: [[[f64; 6]; 3]; 2],
    /// Added to the first speed.
    pub bias: f64,
    pub mu: f64,
    pub law: Law,
    pub impulse: [f64; 3],
}

pub struct Problem {
    /// Inverse of each node's mass block, and the block.
    pub inverse: Vec<Six>,
    pub mass: Vec<Six>,
    /// Speeds without any of the rows' impulses.
    pub free: Vec<[f64; 6]>,
    pub rows: Vec<Row>,
}

pub fn times(m: &Six, x: &[f64; 6]) -> [f64; 6] {
    std::array::from_fn(|i| (0..6).map(|j| m[i][j] * x[j]).sum())
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Stiffness of the rows, as a multiple of the mass each one meets.
    pub stiff: f64,
    pub steps: usize,
    /// Largest change of an impulse, relative to the largest impulse, that counts as settled.
    pub settled: f64,
    /// Start every pass from the impulses the last one found.
    pub passes: usize,
    /// Keep the radii until the steps have settled for them.
    pub freeze: bool,
    /// See `firm`; 0 for neither.
    pub heavy: f64,
    pub give: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Inside {
    pub steps: usize,
    /// Mean product of impulse and speed per contact at which to stop.
    pub gap: f64,
    /// How far from the edges to begin, relative to the mean impulse and to `speed`.
    pub start: f64,
    pub speed: f64,
}

#[derive(Default, Debug, Clone)]
pub struct Report {
    pub factorisations: usize,
    pub searches: usize,
    pub blocks: usize,
    pub symbolic_us: f64,
    pub assemble_us: f64,
    pub factor_us: f64,
    pub total_us: f64,
    pub change: Vec<f64>,
    /// Speeds after the last step.
    pub soft: Vec<[f64; 6]>,
}

impl Problem {
    pub fn speeds(&self, u: &[[f64; 6]], bias: bool) -> Vec<[f64; 3]> {
        self.rows
            .iter()
            .map(|r| {
                let one = r.mu == 0. && r.law == Law::Contact;
                let mut s = [if bias { r.bias } else { 0. }, 0., 0.];
                for e in 0..r.nodes {
                    let x = &u[r.node[e]];
                    let m = &r.map[e];
                    // In two halves, so that they can go side by side.
                    let part = |m: &[f64; 6]| {
                        let a = m[0].mul_add(x[0], m[2].mul_add(x[2], m[4] * x[4]));
                        let b = m[1].mul_add(x[1], m[3].mul_add(x[3], m[5] * x[5]));
                        a + b
                    };
                    s[0] += part(&m[0]);
                    if !one {
                        s[1] += part(&m[1]);
                        s[2] += part(&m[2]);
                    }
                }
                s
            })
            .collect()
    }

    /// Generalised impulses of the rows.
    pub fn gather(&self, impulses: &[[f64; 3]]) -> Vec<[f64; 6]> {
        let mut g = vec![[0.; 6]; self.free.len()];
        for (r, p) in self.rows.iter().zip(impulses) {
            if *p == [0.; 3] {
                continue;
            }
            for e in 0..r.nodes {
                let to = &mut g[r.node[e]];
                let m = &r.map[e];
                if p[1] == 0. && p[2] == 0. {
                    for j in 0..6 {
                        to[j] = m[0][j].mul_add(p[0], to[j]);
                    }
                } else {
                    let old = *to;
                    *to = std::array::from_fn(|j| m[0][j].mul_add(p[0], m[1][j].mul_add(p[1], m[2][j].mul_add(p[2], old[j]))));
                }
            }
        }
        g
    }

    /// Speeds that these impulses cause.
    pub fn result(&self, impulses: &[[f64; 3]]) -> Vec<[f64; 6]> {
        self.gather(impulses).iter().zip(&self.inverse).zip(&self.free).map(|((g, i), f)| {
            let d = times(i, g);
            std::array::from_fn(|k| f[k] + d[k])
        }).collect()
    }

    /// Like `weight`, but at least the mass of the heavier side (`o.heavy` times), and at least what a row carried
    /// before per `o.give` of speed: what bears a load gives way slowly, however light the pieces are.
    pub fn firm(&self, o: &Options) -> Vec<[f64; 2]> {
        let mut w = self.weight();
        for (w, r) in w.iter_mut().zip(&self.rows) {
            if o.heavy > 0. && r.nodes == 2 {
                for (k, w) in w.iter_mut().enumerate() {
                    for e in 0..2 {
                        let y = times(&self.inverse[r.node[e]], &r.map[e][k]);
                        let give: f64 = (0..6).map(|j| r.map[e][k][j] * y[j]).sum();
                        if give > 0. && *w > 0. {
                            *w = w.max(o.heavy / give);
                        }
                    }
                }
            }
            if o.give > 0. {
                let load = (r.impulse[0].powi(2) + r.impulse[1].powi(2) + r.impulse[2].powi(2)).sqrt() / (o.give * o.stiff);
                w.iter_mut().filter(|w| **w > 0.).for_each(|w| *w = w.max(load));
            }
        }
        w
    }

    /// Interior point steps: hard contacts, each contact's impulse and speed kept inside their cones and led to where
    /// they exclude each other. Sliding obeys Coulomb's law, for the speed's cone is shifted by the sliding speed as it
    /// goes. Rolling and torsion are smoothed balls that sharpen along the way. Returns impulses, steps, last gap.
    pub fn interior(&self, o: &Inside, order: &Symbolic) -> (Vec<[f64; 3]>, usize, f64) {
        type T = [f64; 3];
        let n = self.free.len();
        let m = self.rows.len();
        let dot = |a: &T, b: &T| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let det = |a: &T| a[0] * a[0] - a[1] * a[1] - a[2] * a[2];
        let mul = |a: &T, b: &T| -> T { [dot(a, b), a[0] * b[1] + b[0] * a[1], a[0] * b[2] + b[0] * a[2]] };
        let div = |a: &T, b: &T| -> T {
            let x = (a[0] * b[0] - a[1] * b[1] - a[2] * b[2]) / det(a);
            [x, (b[1] - x * a[1]) / a[0], (b[2] - x * a[2]) / a[0]]
        };
        let app = |w: &[T; 3], x: &T| -> T { [dot(&w[0], x), dot(&w[1], x), dot(&w[2], x)] };
        // Largest step that stays in the cone.
        let reach = |x: &T, d: &T| -> f64 {
            let (a, b, c) = (det(d), x[0] * d[0] - x[1] * d[1] - x[2] * d[2], det(x).max(0.));
            let mut t = f64::INFINITY;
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
        };
        // What a row is: 2 with friction, 1 without, 0 a ball.
        let kind: Vec<u8> = self.rows.iter().map(|r| if r.law != Law::Contact { 0 } else if r.mu > 0. { 2 } else { 1 }).collect();
        let places: Vec<[(usize, bool); 3]> = self.rows.iter().map(|r| {
            let [a, b] = r.node;
            let d = order.at(a, a);
            if r.nodes == 2 { [d, order.at(b, b), order.at(a, b)] } else { [d; 3] }
        }).collect();
        let warm: Vec<T> = self.rows.iter().map(|r| r.impulse).collect();
        let mut u = self.result(&warm);
        let cones = kind.iter().filter(|k| **k > 0).count().max(1) as f64;
        let size = (warm.iter().zip(&kind).filter(|(_, k)| **k > 0).map(|(w, _)| w[0].abs()).sum::<f64>() / cones).max(1.);
        let weight = self.weight();
        // Impulse and speed of each row in cone units: first component of the impulse times mu, of the speed over mu.
        let units = |s: &[T]| -> Vec<T> { s.iter().enumerate().map(|(i, s)| if kind[i] == 2 { [s[0] / self.rows[i].mu, s[1], s[2]] } else { *s }).collect() };
        let shifted = |s: &T| [s[0] + s[1].hypot(s[2]), s[1], s[2]];
        let mut g = units(&self.speeds(&u, true));
        let (mut x, mut z) = (vec![[0.; 3]; m], vec![[0.; 3]; m]);
        for i in 0..m {
            let mu = self.rows[i].mu;
            match kind[i] {
                2 => {
                    let w = [warm[i][0] * mu, warm[i][1], warm[i][2]];
                    x[i] = [w[0].max(w[1].hypot(w[2])) + o.start * size, w[1], w[2]];
                    let s = shifted(&g[i]);
                    z[i] = [s[0].max(s[1].hypot(s[2])) + o.start * o.speed, s[1], s[2]];
                }
                1 => {
                    x[i][0] = warm[i][0].max(0.) + o.start * size;
                    z[i][0] = g[i][0].max(0.) + o.start * o.speed;
                }
                _ => {}
            }
        }
        let mut h = vec![ZERO; order.blocks()];
        let (mut gap, mut count) = (f64::INFINITY, 0);
        let (mut miss, mut lamb) = (vec![[0.; 3]; m], vec![[0.; 3]; m]);
        let (mut scale, mut square) = (vec![[[0.; 3]; 3]; m], vec![[[0.; 3]; 3]; m]);
        for step in 0..=o.steps {
            gap = (0..m).map(|i| match kind[i] { 2 => dot(&x[i], &z[i]), 1 => x[i][0] * z[i][0], _ => 0. }).sum::<f64>() / cones;
            // Balls: impulse radius s / sqrt(s^2 + e^2), e shrinking with the gap.
            let mut matrix = vec![[0.; 4]; m];
            for i in (0..m).filter(|&i| kind[i] == 0) {
                let r = &self.rows[i];
                let (radius, axial) = match r.law {
                    Law::Torsion { of } => { let load = x[of][0] / self.rows[of].mu.max(1e-9); (r.mu * load, 5. * load) }
                    _ => (r.mu, 0.),
                };
                let w = weight[i];
                let e = |radius: f64, w: f64| (radius / w).max(1e-9) * (0.03 + gap.min(1.));
                if radius > 0. && w[1] > 0. {
                    let e = e(radius, w[1]);
                    let q = 1. / (g[i][1] * g[i][1] + g[i][2] * g[i][2] + e * e).sqrt();
                    x[i][1] = -radius * g[i][1] * q;
                    x[i][2] = -radius * g[i][2] * q;
                    let (a, b) = (g[i][1] * q, g[i][2] * q);
                    let c = radius * q;
                    matrix[i] = [0., c * (1. - a * a), -c * a * b, c * (1. - b * b)];
                } else {
                    x[i] = [0.; 3];
                }
                if axial > 0. && w[0] > 0. {
                    let e = e(axial, w[0]);
                    let q = 1. / (g[i][0] * g[i][0] + e * e).sqrt();
                    x[i][0] = -axial * g[i][0] * q;
                    matrix[i][0] = axial * q * (1. - (g[i][0] * q).powi(2));
                }
            }
            count = step;
            if step == o.steps || gap < o.gap {
                break;
            }
            // Imbalance of the bodies.
            let real: Vec<T> = (0..m).map(|i| match kind[i] { 2 => [x[i][0] / self.rows[i].mu, x[i][1], x[i][2]], 1 => [x[i][0], 0., 0.], _ => x[i] }).collect();
            let pull = self.gather(&real);
            let rest: Vec<[f64; 6]> = (0..n).map(|i| {
                let q = times(&self.mass[i], &std::array::from_fn(|k| u[i][k] - self.free[i][k]));
                std::array::from_fn(|k| pull[i][k] - q[k])
            }).collect();
            h.iter_mut().for_each(|b| *b = ZERO);
            for i in 0..n {
                h[order.at(i, i).0] = self.mass[i];
            }
            for i in 0..m {
                let mu = self.rows[i].mu;
                match kind[i] {
                    2 => {
                        let s = shifted(&g[i]);
                        miss[i] = [s[0] - z[i][0], s[1] - z[i][1], s[2] - z[i][2]];
                        let (dx, dz) = (det(&x[i]).max(1e-300).sqrt(), det(&z[i]).max(1e-300).sqrt());
                        let (a, b) = (x[i].map(|v| v / dx), z[i].map(|v| v / dz));
                        let c = 1. / (2. * (0.5 * (1. + dot(&a, &b))).sqrt());
                        let w = [(a[0] + b[0]) * c, (a[1] - b[1]) * c, (a[2] - b[2]) * c];
                        let eta = (dx / dz).sqrt();
                        let q = 1. / (1. + w[0]);
                        let s = [[w[0], w[1], w[2]], [w[1], 1. + w[1] * w[1] * q, w[1] * w[2] * q], [w[2], w[1] * w[2] * q, 1. + w[2] * w[2] * q]].map(|r| r.map(|v| v * eta));
                        scale[i] = s;
                        lamb[i] = app(&s, &z[i]);
                        square[i] = std::array::from_fn(|a| std::array::from_fn(|b| dot(&s[a], &s[b])));
                        let k = &square[i];
                        // A contact that is all but open holds nothing.
                        if k[0][0] < 1e-5 * weight[i][0] && k[1][1] + k[2][2] < 1e-5 * weight[i][1] {
                            continue;
                        }
                        add_full(&mut h, &self.rows[i], &places[i], &[[k[0][0] / (mu * mu), k[0][1] / mu, k[0][2] / mu], [k[1][0] / mu, k[1][1], k[1][2]], [k[2][0] / mu, k[2][1], k[2][2]]]);
                    }
                    1 => {
                        miss[i][0] = g[i][0] - z[i][0];
                        square[i][0][0] = x[i][0] / z[i][0];
                        if square[i][0][0] > 1e-5 * weight[i][0] {
                            add_one(&mut h, &self.rows[i], &places[i], square[i][0][0]);
                        }
                    }
                    _ => if matrix[i] != [0.; 4] { add(&mut h, &self.rows[i], &places[i], matrix[i]) },
                }
            }
            order.factor(&mut h);
            // Steps for given right hand sides of the complementarity.
            let direction = |c: Option<&[T]>| {
                // W (lamb \ c); without c it is the pure step to zero, and that is -x.
                let aim: Vec<T> = match c {
                    None => x.iter().map(|x| [-x[0], -x[1], -x[2]]).collect(),
                    Some(c) => (0..m).map(|i| match kind[i] { 2 => app(&scale[i], &div(&lamb[i], &c[i])), 1 => [c[i][0] / z[i][0], 0., 0.], _ => [0.; 3] }).collect(),
                };
                let push: Vec<T> = (0..m).map(|i| match kind[i] {
                    2 => {
                        let (t, q) = (&aim[i], app(&square[i], &miss[i]));
                        [(t[0] - q[0]) / self.rows[i].mu, t[1] - q[1], t[2] - q[2]]
                    }
                    1 => [aim[i][0] - square[i][0][0] * miss[i][0], 0., 0.],
                    _ => [0.; 3],
                }).collect();
                let force = self.gather(&push);
                let mut du = vec![[0.; 6]; n];
                (0..n).for_each(|i| du[order.place[i]] = std::array::from_fn(|k| rest[i][k] + force[i][k]));
                order.solve(&h, &mut du);
                let du: Vec<[f64; 6]> = (0..n).map(|i| du[order.place[i]]).collect();
                let dg = units(&self.speeds(&du, false));
                let mut dx = vec![[0.; 3]; m];
                let mut dz = vec![[0.; 3]; m];
                let mut t = f64::INFINITY;
                for i in 0..m {
                    match kind[i] {
                        2 => {
                            dz[i] = std::array::from_fn(|k| dg[i][k] + miss[i][k]);
                            let q = app(&square[i], &dz[i]);
                            dx[i] = std::array::from_fn(|k| aim[i][k] - q[k]);
                            t = t.min(reach(&x[i], &dx[i])).min(reach(&z[i], &dz[i]));
                        }
                        1 => {
                            dz[i][0] = dg[i][0] + miss[i][0];
                            dx[i][0] = aim[i][0] - square[i][0][0] * dz[i][0];
                            if dx[i][0] < 0. { t = t.min(-x[i][0] / dx[i][0]); }
                            if dz[i][0] < 0. { t = t.min(-z[i][0] / dz[i][0]); }
                        }
                        _ => {}
                    }
                }
                (du, dg, dx, dz, t)
            };
            let first: Vec<T> = (0..m).map(|i| match kind[i] { 2 => mul(&lamb[i], &lamb[i]).map(|v| -v), 1 => [-x[i][0] * z[i][0], 0., 0.], _ => [0.; 3] }).collect();
            let (_, _, ax, az, t) = direction(None);
            let sigma = (1. - t.min(1.)).powi(3);
            let second: Vec<T> = (0..m).map(|i| match kind[i] {
                2 => {
                    // Mehrotra's correction in the scaled space: W^-1 dx = lamb \ c - W dz.
                    let wz = app(&scale[i], &az[i]);
                    let wx: T = std::array::from_fn(|k| -lamb[i][k] - wz[k]);
                    let q = mul(&wx, &wz);
                    [first[i][0] - q[0] + sigma * gap, first[i][1] - q[1], first[i][2] - q[2]]
                }
                1 => [first[i][0] - ax[i][0] * az[i][0] + sigma * gap, 0., 0.],
                _ => [0.; 3],
            }).collect();
            let (du, dg, dx, dz, t) = direction(Some(&second));
            let t = (0.99 * t).min(1.);
            for i in 0..n {
                (0..6).for_each(|k| u[i][k] += t * du[i][k]);
            }
            for i in 0..m {
                for k in 0..3 {
                    g[i][k] += t * dg[i][k];
                    x[i][k] += t * dx[i][k];
                    z[i][k] += t * dz[i][k];
                }
            }
        }
        let real: Vec<T> = (0..m).map(|i| match kind[i] { 2 => [x[i][0] / self.rows[i].mu, x[i][1], x[i][2]], 1 => [x[i][0], 0., 0.], _ => x[i] }).collect();
        // The speeds that the impulses give must be those it worked with.
        let off = self.result(&real).iter().zip(&u).take(n - 1).flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs())).fold(0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
        (real, count, gap.max(if off < o.speed { 0. } else { f64::INFINITY }))
    }

    /// Per row, normal and across: 1 / (speed per unit impulse).
    pub fn weight(&self) -> Vec<[f64; 2]> {
        self.rows
            .iter()
            .map(|r| {
                let mut k = [0.; 3];
                for e in 0..r.nodes {
                    for (k, m) in k.iter_mut().zip(&r.map[e]) {
                        let y = times(&self.inverse[r.node[e]], m);
                        *k += (0..6).map(|j| m[j] * y[j]).sum::<f64>();
                    }
                }
                let w = |x: f64| if x > 0. { 1. / x } else { 0. };
                [w(k[0]), w(k[1].max(k[2]))]
            })
            .collect()
    }

    /// Bounds of the first component and radius of the others for these impulses.
    #[inline(always)]
    fn limits(&self, i: usize, impulses: &[[f64; 3]]) -> (f64, f64, f64) {
        let r = &self.rows[i];
        match r.law {
            Law::Contact => (0., f64::INFINITY, r.mu * impulses[i][0].max(0.)),
            Law::Torsion { of } => {
                let load = impulses[of][0].max(0.);
                (-5. * load, 5. * load, r.mu * load)
            }
            Law::Rolling => (0., 0., r.mu),
        }
    }

    /// How far each row is from its law, as a speed.
    pub fn errors(&self, impulses: &[[f64; 3]]) -> Vec<f64> {
        let s = self.speeds(&self.result(impulses), true);
        let w = self.weight();
        (0..self.rows.len())
            .map(|i| {
                let (lo, hi, radius) = self.limits(i, impulses);
                let z = [impulses[i][0] - s[i][0] * w[i][0], impulses[i][1] - s[i][1] * w[i][1], impulses[i][2] - s[i][2] * w[i][1]];
                let (y, _) = cut(z, lo, hi, radius);
                let across = (y[1] - impulses[i][1]).hypot(y[2] - impulses[i][2]);
                let part = |x: f64, w: f64| if w > 0. { x.abs() / w } else { 0. };
                part(y[0] - impulses[i][0], w[i][0]).max(part(across, w[i][1]))
            })
            .collect()
    }

    /// One ordinary sweep: every row in turn, against the speeds the others have left. Returns the largest change.
    pub fn sweep(&self, weight: &[[f64; 2]], impulses: &mut [[f64; 3]], u: &mut [[f64; 6]]) -> f64 {
        let mut largest = 0f64;
        for (i, r) in self.rows.iter().enumerate() {
            let mut s = [r.bias, 0., 0.];
            for e in 0..r.nodes {
                for k in 0..3 {
                    s[k] += (0..6).map(|j| r.map[e][k][j] * u[r.node[e]][j]).sum::<f64>();
                }
            }
            let old = impulses[i];
            impulses[i][0] = old[0] - s[0] * weight[i][0];
            let (lo, hi, radius) = self.limits(i, impulses);
            let y = keep([impulses[i][0], old[1] - s[1] * weight[i][1], old[2] - s[2] * weight[i][1]], lo, hi, radius);
            impulses[i] = y;
            let d: [f64; 3] = std::array::from_fn(|k| y[k] - old[k]);
            if d == [0.; 3] {
                continue;
            }
            for e in 0..r.nodes {
                let g: [f64; 6] = std::array::from_fn(|j| (0..3).map(|k| r.map[e][k][j] * d[k]).sum());
                let du = times(&self.inverse[r.node[e]], &g);
                for j in 0..6 {
                    u[r.node[e]][j] += du[j];
                }
            }
            largest = largest.max(d.iter().map(|x| x.abs()).fold(0., f64::max));
        }
        largest
    }

    pub fn joined(&self) -> Vec<(usize, usize)> {
        let mut j: Vec<_> = self.rows.iter().filter(|r| r.nodes == 2).map(|r| (r.node[0].min(r.node[1]), r.node[0].max(r.node[1]))).collect();
        j.sort_unstable();
        j.dedup();
        j
    }

    /// A few steps with the radii one step behind, which finds the active contacts, then steps on the laws themselves;
    /// `o.passes` times, each around the impulses of the last. None if the last pass did not come to an end.
    pub fn answer(&self, o: &Options, order: &Symbolic) -> Option<Vec<[f64; 3]>> {
        let (_, report) = self.solve(&Options { passes: 1, ..*o }, Some(order), |_| {});
        let mut u = report.soft;
        let mut base: Vec<[f64; 3]> = self.rows.iter().map(|r| r.impulse).collect();
        let mut left = 0.;
        for _ in 0..o.passes {
            let (now, sizes) = self.finish(o, order, &base, &mut u);
            left = *sizes.last().unwrap();
            base = now;
        }
        (left < 100. * o.settled).then_some(base)
    }

    /// Newton steps on the laws as they are, radii and all, from speeds already near the answer. The matrix is not
    /// symmetric: sliding friction follows the normal impulse. A step that does not lower the imbalance is shortened.
    /// Returns the impulses and the imbalance (as a speed) after every step, for this base.
    pub fn finish(&self, o: &Options, order: &Symbolic, base: &[[f64; 3]], u: &mut Vec<[f64; 6]>) -> (Vec<[f64; 3]>, Vec<f64>) {
        let n = self.free.len();
        let weight = self.firm(o);
        let places: Vec<[(usize, bool); 3]> = self.rows.iter().map(|r| {
            let [a, b] = r.node;
            let d = order.at(a, a);
            if r.nodes == 2 { [d, order.at(b, b), order.at(a, b)] } else { [d; 3] }
        }).collect();
        // Impulses at given speeds; a torsion row stands after its contact.
        let impulses = |s: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let mut p = vec![[0.; 3]; s.len()];
            for i in 0..s.len() {
                let (wn, wt) = (o.stiff * weight[i][0], o.stiff * weight[i][1]);
                let z = [base[i][0] - wn * s[i][0], base[i][1] - wt * s[i][1], base[i][2] - wt * s[i][2]];
                p[i][0] = z[0].max(0.);
                let (lo, hi, radius) = self.limits(i, &p);
                p[i] = keep(z, lo, hi, radius);
            }
            p
        };
        let imbalance = |u: &[[f64; 6]], p: &[[f64; 3]]| -> (Vec<[f64; 6]>, f64) {
            let g = self.gather(p);
            let mut size = 0.;
            let r = (0..n).map(|i| {
                let m = times(&self.mass[i], &std::array::from_fn(|k| u[i][k] - self.free[i][k]));
                let r: [f64; 6] = std::array::from_fn(|k| g[i][k] - m[k]);
                let v = times(&self.inverse[i], &r);
                size += (0..6).map(|k| r[k] * v[k]).sum::<f64>();
                r
            }).collect();
            (r, size.sqrt())
        };
        let mut s = self.speeds(u, true);
        let mut now = impulses(&s);
        let (mut r, mut size) = imbalance(u, &now);
        let mut sizes = vec![size];
        let (mut h, mut up) = (vec![ZERO; order.blocks()], vec![ZERO; order.blocks()]);
        for _ in 0..o.steps {
            h.iter_mut().for_each(|b| *b = ZERO);
            up.iter_mut().for_each(|b| *b = ZERO);
            for i in 0..n {
                h[order.at(i, i).0] = self.mass[i];
            }
            for (i, row) in self.rows.iter().enumerate() {
                let (wn, wt) = (o.stiff * weight[i][0], o.stiff * weight[i][1]);
                let (lo, hi, radius) = self.limits(i, &now);
                let z = [base[i][0] - wn * s[i][0], base[i][1] - wt * s[i][1], base[i][2] - wt * s[i][2]];
                let (_, d) = cut(z, lo, hi, radius);
                if d == [0.; 4] {
                    continue;
                }
                let across = z[1].hypot(z[2]);
                let slide = if row.law == Law::Contact && across > radius && d[0] > 0. { row.mu * wn / across } else { 0. };
                let w = [[d[0] * wn, 0., 0.], [slide * z[1], d[1] * wt, d[2] * wt], [slide * z[2], d[2] * wt, d[3] * wt]];
                // w map, and w' map for the part kept transposed.
                let mut right = [[[0.; 6]; 3]; 2];
                let mut left = [[[0.; 6]; 3]; 2];
                for e in 0..row.nodes {
                    for a in 0..3 {
                        for b in 0..3 {
                            for j in 0..6 {
                                right[e][a][j] += w[a][b] * row.map[e][b][j];
                                left[e][a][j] += w[b][a] * row.map[e][b][j];
                            }
                        }
                    }
                }
                let put = |block: &mut Six, l: &[[f64; 6]; 3], r: &[[f64; 6]; 3]| {
                    for i in 0..6 {
                        for j in 0..6 {
                            block[i][j] += l[0][i] * r[0][j] + l[1][i] * r[1][j] + l[2][i] * r[2][j];
                        }
                    }
                };
                put(&mut h[places[i][0].0], &row.map[0], &right[0]);
                if row.nodes == 2 {
                    put(&mut h[places[i][1].0], &row.map[1], &right[1]);
                    let (t, swapped) = places[i][2];
                    let (low, high) = if swapped { (1, 0) } else { (0, 1) };
                    put(&mut h[t], &row.map[low], &right[high]);
                    // The block (high, low), transposed: (map_high' w map_low)' = (w map_low)' map_high.
                    put(&mut up[t], &right[low], &row.map[high]);
                }
                let _ = left;
            }
            order.factor_both(&mut h, &mut up);
            let mut du = vec![[0.; 6]; n];
            (0..n).for_each(|i| du[order.place[i]] = r[i]);
            order.solve_both(&h, &up, &mut du);
            let mut x = 1.;
            let mut better = false;
            for _ in 0..6 {
                let next: Vec<[f64; 6]> = (0..n).map(|i| std::array::from_fn(|k| u[i][k] + x * du[order.place[i]][k])).collect();
                let s2 = self.speeds(&next, true);
                let p2 = impulses(&s2);
                let (r2, size2) = imbalance(&next, &p2);
                if size2 < size * (1. - 0.1 * x) {
                    (*u, s, now, r, size) = (next, s2, p2, r2, size2);
                    better = true;
                    break;
                }
                x *= 0.5;
            }
            sizes.push(size);
            if !better || size < o.settled {
                break;
            }
        }
        (now, sizes)
    }

    /// Impulses that satisfy the laws, from those the rows carry. `trace` sees them after every step.
    pub fn solve(&self, o: &Options, order: Option<&Symbolic>, mut trace: impl FnMut(&[[f64; 3]])) -> (Vec<[f64; 3]>, Report) {
        let clock = std::time::Instant::now();
        let mut report = Report::default();
        let us = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e6;
        let own;
        let order = match order {
            Some(o) => o,
            None => {
                own = Symbolic::new(self.free.len(), &self.joined());
                &own
            }
        };
        report.symbolic_us = us(clock);
        report.blocks = order.blocks();
        let n = self.free.len();
        let weight = self.firm(o);
        let places: Vec<[(usize, bool); 3]> = self.rows.iter().map(|r| {
            let [a, b] = r.node;
            let d = order.at(a, a);
            if r.nodes == 2 { [d, order.at(b, b), order.at(a, b)] } else { [d; 3] }
        }).collect();
        let mut base: Vec<[f64; 3]> = self.rows.iter().map(|r| r.impulse).collect();
        let mut now = base.clone();
        let mut u = self.result(&base);
        let mut s = self.speeds(&u, true);
        let mut h = vec![ZERO; order.blocks()];
        for _ in 0..o.passes {
            let mut held: Option<Vec<(f64, f64, f64)>> = None;
            for step in 0..o.steps {
                let t = std::time::Instant::now();
                // Impulses at these speeds, with the radii of the last ones.
                let fresh = held.is_none();
                let limits: Vec<_> = held.take().unwrap_or_else(|| (0..self.rows.len()).map(|i| self.limits(i, &now)).collect());
                h.iter_mut().for_each(|b| *b = ZERO);
                for i in 0..n {
                    h[order.at(i, i).0] = self.mass[i];
                }
                let mut next = vec![[0.; 3]; self.rows.len()];
                for (i, r) in self.rows.iter().enumerate() {
                    let (wn, wt) = (o.stiff * weight[i][0], o.stiff * weight[i][1]);
                    let (lo, hi, radius) = limits[i];
                    let z = [base[i][0] - wn * s[i][0], base[i][1] - wt * s[i][1], base[i][2] - wt * s[i][2]];
                    let (y, d) = cut(z, lo, hi, radius);
                    next[i] = y;
                    if d == [0.; 4] {
                        continue;
                    }
                    add(&mut h, r, &places[i], [d[0] * wn, d[1] * wt, d[2] * wt, d[3] * wt]);
                }
                let pull = self.gather(&next);
                let mut du = vec![[0.; 6]; n];
                for i in 0..n {
                    let off: [f64; 6] = std::array::from_fn(|k| u[i][k] - self.free[i][k]);
                    let m = times(&self.mass[i], &off);
                    du[order.place[i]] = std::array::from_fn(|k| pull[i][k] - m[k]);
                }
                report.assemble_us += us(t);
                let t = std::time::Instant::now();
                order.factor(&mut h);
                order.solve(&h, &mut du);
                report.factor_us += us(t);
                report.factorisations += 1;
                let du: Vec<[f64; 6]> = (0..n).map(|i| du[order.place[i]]).collect();
                let ds = self.speeds(&du, false);
                // Along the step, the derivative of a convex function; its zero is wanted.
                let (mut a, mut b) = (0., 0.);
                for i in 0..n {
                    let m = times(&self.mass[i], &du[i]);
                    for k in 0..6 {
                        a += m[k] * (u[i][k] - self.free[i][k]);
                        b += m[k] * du[i][k];
                    }
                }
                let mut slope = |x: f64| {
                    report.searches += 1;
                    let mut f = a + x * b;
                    for i in 0..self.rows.len() {
                        let (wn, wt) = (o.stiff * weight[i][0], o.stiff * weight[i][1]);
                        let (lo, hi, radius) = limits[i];
                        let z = [base[i][0] - wn * (s[i][0] + x * ds[i][0]), base[i][1] - wt * (s[i][1] + x * ds[i][1]), base[i][2] - wt * (s[i][2] + x * ds[i][2])];
                        let y = keep(z, lo, hi, radius);
                        f -= y[0] * ds[i][0] + y[1] * ds[i][1] + y[2] * ds[i][2];
                    }
                    f
                };
                let begin = slope(0.);
                let (mut x, mut low, mut high) = (1., (0., begin), None::<(f64, f64)>);
                for _ in 0..12 {
                    let f = slope(x);
                    if f.abs() <= 0.1 * begin.abs() {
                        break;
                    }
                    if f > 0. { high = Some((x, f)) } else { low = (x, f) }
                    match high {
                        None => break,
                        Some(h) => x = low.0 + (h.0 - low.0) * (-low.1 / (h.1 - low.1)).clamp(0.05, 0.95),
                    }
                }
                for i in 0..n {
                    for k in 0..6 {
                        u[i][k] += x * du[i][k];
                    }
                }
                for (s, d) in s.iter_mut().zip(&ds) {
                    for k in 0..3 {
                        s[k] += x * d[k];
                    }
                }
                // The impulses at the new speeds.
                let (mut change, mut size) = (0f64, 0f64);
                for i in 0..self.rows.len() {
                    let (wn, wt) = (o.stiff * weight[i][0], o.stiff * weight[i][1]);
                    let (lo, hi, radius) = limits[i];
                    let y = keep([base[i][0] - wn * s[i][0], base[i][1] - wt * s[i][1], base[i][2] - wt * s[i][2]], lo, hi, radius);
                    for k in 0..3 {
                        change = change.max((y[k] - now[i][k]).abs());
                        size = size.max(y[k].abs());
                    }
                    now[i] = y;
                }
                trace(&now);
                report.change.push(change / size.max(1e-300));
                if change <= o.settled * size && step > 0 {
                    if fresh || !o.freeze { break; }
                    held = None;
                } else if o.freeze { held = Some(limits); }
            }
            base.clone_from(&now);
            report.soft.clone_from(&u);
            u = self.result(&now);
            s = self.speeds(&u, true);
        }
        report.total_us = us(clock);
        (now, report)
    }
}

/// Nearest allowed impulse.
#[inline(always)]
fn keep(z: [f64; 3], lo: f64, hi: f64, radius: f64) -> [f64; 3] {
    let size = z[1] * z[1] + z[2] * z[2];
    let share = if size > radius * radius { radius / size.sqrt() } else { 1. };
    [z[0].max(lo).min(hi), z[1] * share, z[2] * share]
}

/// Nearest allowed impulse, and how it follows z: along the first, and the symmetric 2 x 2 block of the others.
#[inline(always)]
fn cut(z: [f64; 3], lo: f64, hi: f64, radius: f64) -> ([f64; 3], [f64; 4]) {
    let y = keep(z, lo, hi, radius);
    let first = if z[0] > lo && z[0] < hi { 1. } else { 0. };
    let size = z[1].hypot(z[2]);
    if size <= radius {
        return (y, [first, 1., 0., 1.]);
    }
    let share = radius / size;
    let (a, b) = (z[1] / size, z[2] / size);
    (y, [first, share * b * b, -share * a * b, share * a * a])
}

/// Add map' w map, w symmetric, to the blocks of a row's nodes.
#[inline(always)]
fn add_full(h: &mut [Six], r: &Row, at: &[(usize, bool); 3], w: &[[f64; 3]; 3]) {
    let mut right = [[[0.; 6]; 3]; 2];
    for e in 0..r.nodes {
        let m = &r.map[e];
        for a in 0..3 {
            for j in 0..6 {
                right[e][a][j] = w[a][0].mul_add(m[0][j], w[a][1].mul_add(m[1][j], w[a][2] * m[2][j]));
            }
        }
    }
    // Only what lies on or below the diagonal of these is read, in pairs of columns.
    let mut half = |to: usize, left: &[[f64; 6]; 3], right: &[[f64; 6]; 3]| {
        let block = &mut h[to];
        for i in 0..6 {
            let (a, b, c) = (left[0][i], left[1][i], left[2][i]);
            for j in 0..(i & !1) + 2 {
                block[i][j] = a.mul_add(right[0][j], b.mul_add(right[1][j], c.mul_add(right[2][j], block[i][j])));
            }
        }
    };
    half(at[0].0, &r.map[0], &right[0]);
    if r.nodes == 2 {
        half(at[1].0, &r.map[1], &right[1]);
        let (left, right) = if at[2].1 { (&r.map[1], &right[0]) } else { (&r.map[0], &right[1]) };
        let block = &mut h[at[2].0];
        for i in 0..6 {
            let (a, b, c) = (left[0][i], left[1][i], left[2][i]);
            for j in 0..6 {
                block[i][j] = a.mul_add(right[0][j], b.mul_add(right[1][j], c.mul_add(right[2][j], block[i][j])));
            }
        }
    }
}

/// Add w times map' map of the first speed alone.
#[inline(always)]
fn add_one(h: &mut [Six], r: &Row, at: &[(usize, bool); 3], w: f64) {
    let mut put = |to: usize, left: &[f64; 6], right: &[f64; 6]| {
        let block = &mut h[to];
        for i in 0..6 {
            let a = w * left[i];
            for j in 0..6 {
                block[i][j] = a.mul_add(right[j], block[i][j]);
            }
        }
    };
    let (a, b) = (&r.map[0][0], &r.map[1][0]);
    put(at[0].0, a, a);
    if r.nodes == 2 {
        put(at[1].0, b, b);
        if at[2].1 { put(at[2].0, b, a) } else { put(at[2].0, a, b) }
    }
}

/// Add map' D map to the blocks of a row's nodes.
#[inline(always)]
fn add(h: &mut [Six], r: &Row, at: &[(usize, bool); 3], d: [f64; 4]) {
    let mut w = [[[0.; 6]; 3]; 2];
    for e in 0..r.nodes {
        let m = &r.map[e];
        for j in 0..6 {
            w[e][0][j] = d[0] * m[0][j];
            w[e][1][j] = d[1] * m[1][j] + d[2] * m[2][j];
            w[e][2][j] = d[2] * m[1][j] + d[3] * m[2][j];
        }
    }
    let mut put = |to: usize, left: &[[f64; 6]; 3], right: &[[f64; 6]; 3]| {
        let block = &mut h[to];
        for i in 0..6 {
            for j in 0..6 {
                block[i][j] += left[0][i] * right[0][j] + left[1][i] * right[1][j] + left[2][i] * right[2][j];
            }
        }
    };
    put(at[0].0, &r.map[0], &w[0]);
    if r.nodes == 2 {
        put(at[1].0, &r.map[1], &w[1]);
        if at[2].1 { put(at[2].0, &r.map[1], &w[0]) } else { put(at[2].0, &r.map[0], &w[1]) }
    }
}
