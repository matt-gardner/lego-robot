//! Finds out cheaply that the exact sticking solution of a group would be thrown away (opt-in, LEGOPHYS_STICK_FILTER=1).
//!
//! `stick_exact` solves min 1/2 (v - v0)' M (v - v0) with every row in its cone, and the caller keeps the result only if
//! no loaded row slides. This solves the same problem with a primal-dual interior point method that knows its structure:
//! rows are eliminated, which leaves one 6x6 block per body and per touching pair. As soon as a loaded row slides by
//! more than the distance the exact solution can still have, the answer is known. It never accepts anything: in every
//! other case the exact solver runs as before.
use rapier3d::na::{SMatrix, SVector};

pub(crate) fn on() -> bool {
    crate::env_flag!("LEGOPHYS_STICK_FILTER")
}

pub(crate) type M6 = SMatrix<f64, 6, 6>;
pub(crate) type V6 = SVector<f64, 6>;
type M36 = SMatrix<f64, 3, 6>;
type M3 = SMatrix<f64, 3, 3>;
type V3 = SVector<f64, 3>;

/// Cone values are `of` applied to the speeds of `bodies`, plus `known`. A row that is not touching yet has only the
/// first component.
pub(crate) struct Row {
    pub bodies: [Option<usize>; 2],
    pub of: [M36; 2],
    pub known: V3,
    pub touching: bool,
    pub friction: f64,
}

/// Nesterov-Todd scaling of one row: W, its inverse, and W^-2.
struct Scale {
    w: M3,
    inverse: M3,
    inverse_square: M3,
    /// W z = W^-1 s.
    both: V3,
}

fn det(x: &V3) -> f64 {
    let side = (x.y * x.y + x.z * x.z).sqrt();
    (x.x - side) * (x.x + side)
}

impl Scale {
    fn new(s: &V3, z: &V3, touching: bool) -> Scale {
        if !touching {
            let w = (s.x / z.x).sqrt();
            let one = |x: f64| M3::from_diagonal(&V3::new(x, 0., 0.));
            return Scale { w: one(w), inverse: one(1. / w), inverse_square: one(z.x / s.x), both: V3::new((s.x * z.x).sqrt(), 0., 0.) };
        }
        let (ds, dz) = (det(s), det(z));
        let (s1, z1) = (s / ds.sqrt(), z / dz.sqrt());
        let half = ((1. + s1.dot(&z1)) / 2.).sqrt();
        let w = V3::new(s1.x + z1.x, s1.y - z1.y, s1.z - z1.z) / (2. * half);
        let size = (ds / dz).powf(0.25);
        let build = |sign: f64| {
            let (a, b) = (w.y * sign, w.z * sign);
            let f = 1. / (1. + w.x);
            M3::new(w.x, a, b, a, 1. + a * a * f, a * b * f, b, a * b * f, 1. + b * b * f)
        };
        let (forward, back) = (build(1.) * size, build(-1.) / size);
        Scale { w: forward, inverse: back, inverse_square: back * back, both: forward * z }
    }

    /// The x with both o x = y (Jordan product).
    fn divide(&self, y: &V3, touching: bool) -> V3 {
        let l = &self.both;
        if !touching {
            return V3::new(y.x / l.x, 0., 0.);
        }
        let first = (l.x * y.x - l.y * y.y - l.z * y.z) / det(l);
        V3::new(first, (y.y - first * l.y) / l.x, (y.z - first * l.z) / l.x)
    }
}

/// Jordan product.
fn times(a: &V3, b: &V3) -> V3 {
    V3::new(a.dot(b), a.x * b.y + b.x * a.y, a.x * b.z + b.x * a.z)
}

/// Longest step (at most 1) from inside the cone that stays inside.
fn room(x: &V3, d: &V3) -> f64 {
    // The first root of det(x + t d), and of the first component.
    let (a, b, c) = (d.x * d.x - d.y * d.y - d.z * d.z, x.x * d.x - x.y * d.y - x.z * d.z, det(x));
    let mut t: f64 = if d.x < 0. { -x.x / d.x } else { f64::INFINITY };
    let inside = b * b - a * c;
    if inside >= 0. {
        let q = -(b + b.signum() * inside.sqrt());
        for r in [q / a, c / q] {
            if r > 0. {
                t = t.min(r);
            }
        }
    }
    t.min(1.)
}

/// Sparse Cholesky factorisation in 6x6 blocks. The order of elimination (fewest neighbours first) and the places that
/// fill up depend on the touching pairs only.
struct Blocks {
    /// Position of each body in the order of elimination.
    place: Vec<usize>,
    /// Per column: rows below the diagonal and their blocks.
    below: Vec<Vec<usize>>,
    block: Vec<Vec<M6>>,
    diagonal: Vec<M6>,
}

impl Blocks {
    fn new(n: usize, pairs: impl Iterator<Item = [usize; 2]>) -> Blocks {
        let mut near = vec![std::collections::BTreeSet::new(); n];
        for [a, b] in pairs {
            near[a].insert(b);
            near[b].insert(a);
        }
        let (mut place, mut left, mut columns) = (vec![0; n], vec![true; n], Vec::with_capacity(n));
        for k in 0..n {
            let i = (0..n).filter(|&i| left[i]).min_by_key(|&i| near[i].len()).unwrap();
            left[i] = false;
            place[i] = k;
            let around: Vec<usize> = std::mem::take(&mut near[i]).into_iter().collect();
            for &a in &around {
                near[a].remove(&i);
                near[a].extend(around.iter().copied().filter(|&b| b != a));
            }
            columns.push(around);
        }
        let below: Vec<Vec<usize>> = columns
            .into_iter()
            .map(|c| {
                let mut c: Vec<usize> = c.into_iter().map(|i| place[i]).collect();
                c.sort_unstable();
                c
            })
            .collect();
        let block = below.iter().map(|c| vec![M6::zeros(); c.len()]).collect();
        Blocks { place, below, block, diagonal: vec![M6::zeros(); n] }
    }

    fn clear(&mut self) {
        self.diagonal.fill(M6::zeros());
        self.block.iter_mut().for_each(|c| c.fill(M6::zeros()));
    }

    /// Add `x` at (row `a`, column `b`), and its transpose at the mirrored place.
    fn add(&mut self, a: usize, b: usize, x: &M6) {
        let (a, b) = (self.place[a], self.place[b]);
        if a == b {
            self.diagonal[a] += x;
        } else {
            let (row, column) = (a.max(b), a.min(b));
            let at = self.below[column].binary_search(&row).unwrap();
            if a > b { self.block[column][at] += x } else { self.block[column][at] += x.transpose() }
        }
    }

    /// False if the matrix is not positive definite in floating point.
    fn factor(&mut self) -> bool {
        for k in 0..self.diagonal.len() {
            let Some(l) = self.diagonal[k].cholesky() else { return false };
            let l = l.unpack();
            self.diagonal[k] = l;
            let mut column = std::mem::take(&mut self.block[k]);
            for x in &mut column {
                // x L'^-1
                for j in 0..6 {
                    for i in 0..j {
                        let f = l[(j, i)];
                        let from = x.column(i).into_owned();
                        x.column_mut(j).axpy(-f, &from, 1.);
                    }
                    x.column_mut(j).scale_mut(1. / l[(j, j)]);
                }
            }
            for (j, &b) in self.below[k].iter().enumerate() {
                let right = column[j].transpose();
                self.diagonal[b] -= column[j] * right;
                let mut at = 0;
                for (i, &a) in self.below[k].iter().enumerate().skip(j + 1) {
                    while self.below[b][at] != a {
                        at += 1;
                    }
                    self.block[b][at] -= column[i] * right;
                }
            }
            self.block[k] = column;
        }
        true
    }

    fn solve(&self, x: &[V6]) -> Vec<V6> {
        let mut y = vec![V6::zeros(); x.len()];
        self.place.iter().zip(x).for_each(|(&p, x)| y[p] = *x);
        for k in 0..y.len() {
            self.diagonal[k].solve_lower_triangular_mut(&mut y[k]);
            let now = y[k];
            self.below[k].iter().zip(&self.block[k]).for_each(|(&i, l)| y[i] -= l * now);
        }
        for k in (0..y.len()).rev() {
            for (&i, l) in self.below[k].iter().zip(&self.block[k]) {
                let from = l.tr_mul(&y[i]);
                y[k] -= from;
            }
            self.diagonal[k].tr_solve_lower_triangular_mut(&mut y[k]);
        }
        self.place.iter().map(|&p| y[p]).collect()
    }
}

/// Whether a loaded row certainly slides by more than `slide` in the exact solution. `mass` and `start` per body.
pub(crate) fn slides(mass: &[M6], start: &[V6], rows: &[Row], slide: f64) -> bool {
    let n = mass.len();
    let apply = |v: &[V6], i: usize| {
        let r = &rows[i];
        (0..2).filter_map(|k| r.bodies[k].map(|b| r.of[k] * v[b])).sum::<V3>()
    };
    let gather = |z: &[V3]| {
        let mut out = vec![V6::zeros(); n];
        for (r, z) in rows.iter().zip(z) {
            for k in 0..2 {
                if let Some(b) = r.bodies[k] {
                    out[b] += r.of[k].tr_mul(z);
                }
            }
        }
        out
    };
    let all = 0..rows.len();
    let one = V3::new(1., 0., 0.);
    let mut v = start.to_vec();
    let first: Vec<V3> = all.clone().map(|i| apply(&v, i) + rows[i].known).collect();
    let size = first.iter().map(|x| x.amax()).fold(1e-3, f64::max);
    let mut s: Vec<V3> = first.iter().map(|x| x + one * ((x.y * x.y + x.z * x.z).sqrt() - x.x).max(0.) + one * (0.1 * size)).collect();
    let heavy = mass.iter().map(|m| m[(0, 0)]).sum::<f64>() / n as f64;
    let mut z = vec![one * (0.1 * size * heavy); rows.len()];
    // How fast a row's directions move per unit impulse along them.
    let light: Vec<M6> = mass.iter().map(|m| m.try_inverse().unwrap_or_else(M6::zeros)).collect();
    let mobile: Vec<V3> = rows.iter().map(|r| (0..2).filter_map(|k| r.bodies[k].map(|b| (r.of[k] * light[b] * r.of[k].transpose()).diagonal())).sum()).collect();
    let pairs = rows.iter().filter_map(|r| r.bodies[0].zip(r.bodies[1]).map(|(a, b)| [a, b]));
    let mut blocks = Blocks::new(n, pairs);
    let mut before = f64::INFINITY;
    for _ in 0..40 {
        let gap: f64 = s.iter().zip(&z).map(|(s, z)| s.dot(z)).sum();
        let mu = gap / rows.len() as f64;
        let off: Vec<V3> = all.clone().map(|i| apply(&v, i) + rows[i].known - s[i]).collect();
        let pull = gather(&z);
        let force: Vec<V6> = (0..n).map(|i| mass[i] * (v[i] - start[i]) - pull[i]).collect();
        // The energy is strongly convex, so with forces in balance the exact solution is no farther than sqrt(2 gap) in the
        // mass norm. A force left over is the same as another start, and moves the solution by no more than the start.
        let away = (2. * gap).sqrt() + force.iter().zip(&light).map(|(f, l)| f.dot(&(l * f))).sum::<f64>().max(0.).sqrt();
        let feasible = off.iter().map(|x| x.amax()).fold(0., f64::max) < 1e-3 * slide;
        // Rounding ends the progress at some point.
        if !gap.is_finite() || gap > 0.99 * before {
            return false;
        }
        before = gap;
        if feasible {
            let load = |i: usize| z[i].x / rows[i].friction;
            let most = all.clone().map(load).fold(0., f64::max);
            let (mut sure, mut open) = (false, false);
            // Load times opening speed is about `mu` in a row that carries nothing; one that slides or presses is far above.
            let loaded = |i: usize| z[i].x * s[i].x > 1e3 * mu;
            for i in all.clone().filter(|&i| load(i) > 1e-6 * most) {
                // Values are divided by friction in the first direction; undo it.
                let undo = V3::new(rows[i].friction, 1., 1.);
                let x = (s[i]).component_mul(&undo);
                let far = mobile[i].map(|k| k.sqrt() * away).component_mul(&undo);
                sure |= loaded(i) && (x.abs() - far).max() > slide;
                open |= (x.abs() + far).max() > slide;
            }
            if sure || !open {
                return sure;
            }
        }
        let scales: Vec<Scale> = all.clone().map(|i| Scale::new(&s[i], &z[i], rows[i].touching)).collect();
        blocks.clear();
        for (i, m) in mass.iter().enumerate() {
            blocks.add(i, i, m);
        }
        for (r, w) in rows.iter().zip(&scales) {
            for k in 0..2 {
                let Some(a) = r.bodies[k] else { continue };
                let part = r.of[k].tr_mul(&w.inverse_square);
                blocks.add(a, a, &(part * r.of[k]));
                if let (0, Some(b)) = (k, r.bodies[1]) {
                    blocks.add(a, b, &(part * r.of[1]));
                }
            }
        }
        if !blocks.factor() {
            return false;
        }
        let step = |target: &dyn Fn(usize) -> V3| {
            let c: Vec<V3> = all.clone().map(|i| scales[i].w * target(i) - off[i]).collect();
            let back = gather(&all.clone().map(|i| scales[i].inverse_square * c[i]).collect::<Vec<_>>());
            let dv = blocks.solve(&back.iter().zip(&force).map(|(a, b)| a - b).collect::<Vec<_>>());
            let moved: Vec<V3> = all.clone().map(|i| apply(&dv, i)).collect();
            let dz: Vec<V3> = all.clone().map(|i| scales[i].inverse_square * (c[i] - moved[i])).collect();
            let ds: Vec<V3> = moved.iter().zip(&off).map(|(m, o)| m + o).collect();
            let far = all.clone().map(|i| room(&s[i], &ds[i]).min(room(&z[i], &dz[i]))).fold(1., f64::min);
            (dv, ds, dz, far)
        };
        let (_, ds, dz, far) = step(&|i| -scales[i].both);
        let centre = (1. - far).powi(3) * mu;
        let (dv, ds, dz, far) = step(&|i| {
            let w = &scales[i];
            let both = times(&w.both, &w.both) + times(&(w.inverse * ds[i]), &(w.w * dz[i])) - one * centre;
            -w.divide(&both, rows[i].touching)
        });
        let far = if far < 1. { 0.99 * far } else { 1. };
        v.iter_mut().zip(&dv).for_each(|(x, d)| *x += d * far);
        s.iter_mut().zip(&ds).for_each(|(x, d)| *x += d * far);
        z.iter_mut().zip(&dz).for_each(|(x, d)| *x += d * far);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::Vector3;

    /// A flat 1 kg block that moves over the table at `speed` while it would fall at 5 mm/s without it. Low enough not to
    /// tip over its front edge before it slides.
    fn block(speed: f64, friction: f64) -> bool {
        let mut mass = M6::identity();
        (3..6).for_each(|k| mass[(k, k)] = 10.);
        let rows: Vec<Row> = [(-4., -4.), (-4., 4.), (4., -4.), (4., 4.)]
            .iter()
            .map(|&(x, y)| {
                let mut of = M36::zeros();
                for (j, dir) in [Vector3::z(), Vector3::x(), Vector3::y()].iter().enumerate() {
                    let (scale, turn) = (if j == 0 { 1. / friction } else { 1. }, Vector3::new(x, y, -1.).cross(dir));
                    for e in 0..3 {
                        of[(j, e)] = scale * dir[e];
                        of[(j, 3 + e)] = scale * turn[e];
                    }
                }
                Row { bodies: [None, Some(0)], of: [M36::zeros(), of], known: V3::zeros(), touching: true, friction }
            })
            .collect();
        slides(&[mass], &[V6::new(speed, 0., -5., 0., 0., 0.)], &rows, 1e-3)
    }

    #[test]
    fn only_a_block_beyond_the_friction_limit_is_said_to_slide() {
        // Friction can take up to 5 mm/s times the coefficient.
        for friction in [0.1, 0.3, 0.5, 1.] {
            for share in [0., 0.5, 0.95, 0.999] {
                assert!(!block(5. * friction * share, friction), "friction {friction}, {share} of the limit");
            }
        }
        // Beyond the limit it may also give up, as it does for friction 1 (its gap grows at first): then the exact solver
        // decides. These it has to find.
        for friction in [0.1, 0.5] {
            assert!(block(5. * friction * 1.05, friction), "friction {friction}, beyond the limit");
        }
    }

    #[test]
    fn blocks_solve_a_ring_of_bodies() {
        // Every body touches the next one; the elimination has to fill in blocks.
        let n = 7;
        let pairs = || (0..n).map(|i| [i, (i + 1) % n]);
        let mut a = Blocks::new(n, pairs());
        let part = |i: usize| M6::from_fn(|r, c| ((r * 5 + c * 3 + i) % 7) as f64 / 10.);
        let mut full = rapier3d::na::DMatrix::<f64>::zeros(6 * n, 6 * n);
        for i in 0..n {
            let own = M6::identity() * 20.;
            a.add(i, i, &own);
            full.view_mut((6 * i, 6 * i), (6, 6)).copy_from(&own);
        }
        for (k, [i, j]) in pairs().enumerate() {
            a.add(i, j, &part(k));
            full.view_mut((6 * i, 6 * j), (6, 6)).copy_from(&part(k));
            full.view_mut((6 * j, 6 * i), (6, 6)).copy_from(&part(k).transpose());
        }
        assert!(a.factor());
        let x: Vec<V6> = (0..n).map(|i| V6::from_fn(|r, _| (i * 6 + r) as f64 - 20.)).collect();
        let right = full * rapier3d::na::DVector::from_iterator(6 * n, x.iter().flat_map(|v| v.iter().copied()));
        let right: Vec<V6> = (0..n).map(|i| V6::from_fn(|r, _| right[6 * i + r])).collect();
        for (found, x) in a.solve(&right).iter().zip(&x) {
            assert!((found - x).amax() < 1e-10);
        }
    }
}
