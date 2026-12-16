//! DIAG LEGOPHYS_BLOCK_QP=1: per-body block LCP as its velocity-space QP.
//!
//!   min 1/2 w^T M w   s.t.   J w + u_free >= 0
//!
//! over the 6k DOF of the block's dynamic bodies, with u_free = u - J K J^T
//! lambda_old (the velocity error with the block rows' own impulses removed)
//! and K = M^-1 = C C^T. As a least-distance program in y = C^-1 w (A = J C,
//! h = -u_free): Lawson-Hanson NNLS on E = [A^T; h^T], f = e_last gives
//! lambda = z / (1 - h.z), a basic multiplier vector (<= 6k+1 nonzeros), so no
//! nullspace load. Delta = lambda - lambda_old is applied through the rows.
//! No epsilon, no residual guards; finite check, infeasibility and
//! iteration-cap outcomes are counted under LEGOPHYS_BLOCK_STATS.
//! Normal rows only: friction impulses are untouched here (as on the LU
//! path); the following PGS sweeps re-solve friction against the corrected
//! normal loads. Memory is O(n * 6k): E^T E is never formed.
use crate::{Body, Contact};
use rapier3d::na::{DMatrix, DVector, Matrix6};

pub(crate) fn enabled() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK_QP").ok().as_deref() == Some("1"))
}

/// LEGOPHYS_BLOCK_QP_COLD=1 disables the warm-started passive set.
fn warm_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_QP_COLD").is_none())
}

#[derive(Default)]
struct Stats {
    solves: u64,
    iters: u64,
    max_iters: u64,
    capped_applied: u64,
    capped_skipped: u64,
    infeasible: u64,
    nonfinite: u64,
    mass_not_spd: u64,
    nnls_s: f64,
    total_s: f64,
}
impl Drop for Stats {
    fn drop(&mut self) {
        if self.solves > 0 && std::env::var_os("LEGOPHYS_BLOCK_STATS").is_some() {
            report(self);
        }
    }
}
/// Print the running totals now (also printed every 1000 solves and at thread exit).
#[allow(dead_code)]
pub(crate) fn flush_stats() {
    STATS.with(|s| report(&s.borrow()));
}
thread_local! { static STATS: std::cell::RefCell<Stats> = std::cell::RefCell::new(Stats::default()); }

/// Totals line for LEGOPHYS_BLOCK_STATS (printed every 1000 solves and by callers).
fn report(s: &Stats) {
    eprintln!(
        "BLOCKQPSTATS solves {} mean_iters {:.2} max_iters {} capped_applied {} capped_skipped {} infeasible {} nonfinite {} mass_not_spd {} nnls_s {:.3} total_s {:.3}",
        s.solves, s.iters as f64 / s.solves.max(1) as f64, s.max_iters, s.capped_applied, s.capped_skipped, s.infeasible, s.nonfinite, s.mass_not_spd, s.nnls_s, s.total_s
    );
}

/// Incremental Cholesky/QR factor of E_P: R upper-triangular with
/// R^T R = E_P^T E_P over the ordered passive columns `cols`.
struct Factor {
    r: DMatrix<f64>,
    cols: Vec<usize>,
}
impl Factor {
    fn new(cap: usize) -> Self {
        Factor { r: DMatrix::zeros(cap, cap), cols: Vec::with_capacity(cap) }
    }
    fn add(&mut self, e: &DMatrix<f64>, j: usize) -> bool {
        let p = self.cols.len();
        if p >= self.r.nrows() {
            return false;
        }
        let ej = e.column(j);
        let mut l = vec![0.; p];
        for k in 0..p {
            let mut v = e.column(self.cols[k]).dot(&ej);
            for t in 0..k {
                v -= self.r[(t, k)] * l[t];
            }
            l[k] = v / self.r[(k, k)];
        }
        let nn = ej.norm_squared();
        let d2 = nn - l.iter().map(|x| x * x).sum::<f64>();
        if !(d2 > 1e-14 * nn.max(1e-300)) {
            return false;
        }
        for k in 0..p {
            self.r[(k, p)] = l[k];
            self.r[(p, k)] = 0.;
        }
        self.r[(p, p)] = d2.sqrt();
        self.cols.push(j);
        true
    }
    fn remove(&mut self, pos: usize) {
        let p = self.cols.len();
        // Shift columns left, then restore triangularity with Givens rotations.
        for c in pos..p - 1 {
            for t in 0..p {
                self.r[(t, c)] = self.r[(t, c + 1)];
            }
        }
        for t in 0..p {
            self.r[(t, p - 1)] = 0.;
        }
        for k in pos..p - 1 {
            let (a, b) = (self.r[(k, k)], self.r[(k + 1, k)]);
            let h = a.hypot(b);
            if h == 0. {
                continue;
            }
            let (c, s) = (a / h, b / h);
            for t in k..p - 1 {
                let (x, y) = (self.r[(k, t)], self.r[(k + 1, t)]);
                self.r[(k, t)] = c * x + s * y;
                self.r[(k + 1, t)] = -s * x + c * y;
            }
            if self.r[(k, k)] < 0. {
                for t in k..p - 1 {
                    self.r[(k, t)] = -self.r[(k, t)];
                }
            }
        }
        for t in 0..p {
            self.r[(p - 1, t)] = 0.;
        }
        self.cols.remove(pos);
    }
    /// s = (E_P^T E_P)^-1 g_P with g = E^T f.
    fn solve(&self, g: &DVector<f64>) -> Vec<f64> {
        let p = self.cols.len();
        let mut y = vec![0.; p];
        for k in 0..p {
            let mut v = g[self.cols[k]];
            for t in 0..k {
                v -= self.r[(t, k)] * y[t];
            }
            y[k] = v / self.r[(k, k)];
        }
        let mut s = vec![0.; p];
        for k in (0..p).rev() {
            let mut v = y[k];
            for t in k + 1..p {
                v -= self.r[(k, t)] * s[t];
            }
            s[k] = v / self.r[(k, k)];
        }
        s
    }
}

/// Lawson-Hanson NNLS: min |E z - f|, z >= 0 (E is r x m with small r).
/// Returns (z, hit_cap). Each inner step counts one iteration. Memory
/// O(r*m); the passive-set factor is updated incrementally (O(r^2) per
/// add/remove instead of a fresh factorisation).
fn nnls(e: &DMatrix<f64>, f: &DVector<f64>, cap: usize, iters: &mut usize, warm: &[usize]) -> (DVector<f64>, bool) {
    let m = e.ncols();
    let mut z = DVector::<f64>::zeros(m);
    let mut passive = vec![false; m];
    let tol = 1e-12 * e.amax().max(1e-300) * (m as f64);
    let g = e.transpose() * f;
    let mut fac = Factor::new(e.nrows());
    if !warm.is_empty() {
        *iters += 1;
        let mut ok = true;
        for &i in warm {
            if !fac.add(e, i) {
                ok = false;
                break;
            }
        }
        let s = if ok { fac.solve(&g) } else { Vec::new() };
        if ok && s.iter().all(|x| *x > 0.) {
            for (c, &i) in fac.cols.iter().enumerate() {
                z[i] = s[c];
                passive[i] = true;
            }
        } else {
            fac = Factor::new(e.nrows());
        }
    }
    loop {
        let mut ez = f.clone();
        for (j, zj) in z.iter().enumerate() {
            if *zj != 0. {
                ez.axpy(-*zj, &e.column(j), 1.);
            }
        }
        let w = e.transpose() * ez;
        let mut best: Option<(usize, f64)> = None;
        for j in 0..m {
            if !passive[j] && w[j] > tol && best.is_none_or(|(_, v)| w[j] > v) {
                best = Some((j, w[j]));
            }
        }
        let Some((j, _)) = best else { return (z, false) };
        if !fac.add(e, j) {
            return (z, true);
        }
        passive[j] = true;
        loop {
            *iters += 1;
            if *iters > cap {
                return (z, true);
            }
            let s = fac.solve(&g);
            if s.iter().all(|x| *x > 0.) {
                for (c, &i) in fac.cols.iter().enumerate() {
                    z[i] = s[c];
                }
                break;
            }
            let mut alpha = f64::INFINITY;
            for (c, &i) in fac.cols.iter().enumerate() {
                if s[c] <= 0. {
                    alpha = alpha.min(z[i] / (z[i] - s[c]));
                }
            }
            let cols = fac.cols.clone();
            for (c, &i) in cols.iter().enumerate() {
                z[i] += alpha * (s[c] - z[i]);
            }
            for &i in cols.iter().rev() {
                if z[i] <= tol {
                    z[i] = 0.;
                    passive[i] = false;
                    let pos = fac.cols.iter().position(|&x| x == i).unwrap();
                    fac.remove(pos);
                }
            }
        }
    }
}

#[allow(dead_code)]
fn nnls_dense(e: &DMatrix<f64>, f: &DVector<f64>, cap: usize, iters: &mut usize, warm: &[usize]) -> (DVector<f64>, bool) {
    let m = e.ncols();
    let mut z = DVector::<f64>::zeros(m);
    let mut passive = vec![false; m];
    let tol = 1e-12 * e.amax().max(1e-300) * (m as f64);
    // Memory O(r*m): never form E^T E. The passive-set LS uses the Gram of
    // E_P's columns only (|P| <= r), the dual is two O(r*m) products.
    let ls = |p: &[usize]| -> Option<DVector<f64>> {
        let ep = DMatrix::<f64>::from_fn(e.nrows(), p.len(), |r, c| e[(r, p[c])]);
        let gp = ep.transpose() * &ep;
        let rhs = ep.transpose() * f;
        if let Some(ch) = gp.cholesky() {
            return Some(ch.solve(&rhs));
        }
        ep.svd(true, true).solve(f, 1e-14).ok()
    };
    // Warm start from the previous support when its LS solution is strictly
    // positive (a valid Lawson-Hanson state); otherwise start cold.
    if !warm.is_empty() {
        *iters += 1;
        if let Some(s) = ls(warm) {
            if (0..warm.len()).all(|c| s[c] > 0.) {
                for (c, &i) in warm.iter().enumerate() {
                    z[i] = s[c];
                    passive[i] = true;
                }
            }
        }
    }
    loop {
        let mut ez = f.clone();
        for (j, zj) in z.iter().enumerate() {
            if *zj != 0. {
                ez.axpy(-*zj, &e.column(j), 1.);
            }
        }
        let w = e.transpose() * ez;
        let mut best: Option<(usize, f64)> = None;
        for j in 0..m {
            if !passive[j] && w[j] > tol && best.is_none_or(|(_, v)| w[j] > v) {
                best = Some((j, w[j]));
            }
        }
        let Some((j, _)) = best else { return (z, false) };
        passive[j] = true;
        loop {
            *iters += 1;
            if *iters > cap {
                return (z, true);
            }
            let p: Vec<usize> = (0..m).filter(|&i| passive[i]).collect();
            let Some(s) = ls(&p) else { return (z, true) };
            if (0..p.len()).all(|c| s[c] > 0.) {
                for (c, &i) in p.iter().enumerate() {
                    z[i] = s[c];
                }
                break;
            }
            let mut alpha = f64::INFINITY;
            for (c, &i) in p.iter().enumerate() {
                if s[c] <= 0. {
                    alpha = alpha.min(z[i] / (z[i] - s[c]));
                }
            }
            for (c, &i) in p.iter().enumerate() {
                z[i] += alpha * (s[c] - z[i]);
                if z[i] <= tol {
                    z[i] = 0.;
                    passive[i] = false;
                }
            }
        }
    }
}

struct Geo {
    jrow: DMatrix<f64>,
    kfull: DMatrix<f64>,
    /// E with an empty last row (h is filled per call).
    e: DMatrix<f64>,
}
thread_local! {
    /// Per-solve_with cache: J, K, C and A = J C depend only on normals, arms
    /// and inverse mass/inertia, all constant within one solve_with call.
    static GEO: std::cell::RefCell<std::collections::HashMap<Vec<usize>, Option<std::rc::Rc<Geo>>>> = Default::default();
}
/// Called at the start of each solve_with (geometry may change between calls).
pub(crate) fn begin_solve() {
    GEO.with(|g| g.borrow_mut().clear());
}
fn geometry(b: &[Body], all: &[Contact], rows: &[usize]) -> Option<Geo> {
    let n = rows.len();
    let mut bodies: Vec<usize> = Vec::new();
    for &i in rows {
        for &k in &all[i].pair {
            if b[k].inverse_mass != 0. && !bodies.contains(&k) {
                bodies.push(k);
            }
        }
    }
    let kb = bodies.len();
    let dim = 6 * kb;
    let mut jrow = DMatrix::<f64>::zeros(n, dim);
    for (i, &ri) in rows.iter().enumerate() {
        let c = &all[ri];
        for (s, k, r) in [(-1., c.pair[0], c.arms[0]), (1., c.pair[1], c.arms[1])] {
            if b[k].inverse_mass == 0. {
                continue;
            }
            let slot = bodies.iter().position(|&x| x == k).unwrap();
            let rn = r.cross(&c.normal);
            for (a, v) in [c.normal.x, c.normal.y, c.normal.z, rn.x, rn.y, rn.z].into_iter().enumerate() {
                jrow[(i, 6 * slot + a)] += s * v;
            }
        }
    }
    let mut kfull = DMatrix::<f64>::zeros(dim, dim);
    let mut cfull = DMatrix::<f64>::zeros(dim, dim);
    for (s, &k) in bodies.iter().enumerate() {
        let mut m6 = Matrix6::<f64>::zeros();
        for d in 0..3 {
            m6[(d, d)] = b[k].inverse_mass;
        }
        m6.fixed_view_mut::<3, 3>(3, 3).copy_from(&b[k].inverse_inertia);
        let Some(ch) = m6.cholesky() else {
            STATS.with(|s| s.borrow_mut().mass_not_spd += 1);
            return None;
        };
        kfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(&m6);
        cfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(&ch.l());
    }
    let a = &jrow * &cfull;
    let mut e = DMatrix::<f64>::zeros(dim + 1, n);
    e.view_mut((0, 0), (dim, n)).copy_from(&a.transpose());
    Some(Geo { jrow, kfull, e })
}

pub(crate) fn solve(b: &mut [Body], all: &mut [Contact], rows: &[usize], stats: bool) {
    let n = rows.len();
    if n == 0 {
        return;
    }
    let t_start = std::time::Instant::now();
    let geo = GEO.with(|g| {
        let mut g = g.borrow_mut();
        if !g.contains_key(rows) {
            let v = geometry(b, all, rows).map(std::rc::Rc::new);
            g.insert(rows.to_vec(), v);
        }
        g.get(rows).unwrap().clone()
    });
    let Some(geo) = geo else { return };
    let (jrow, kfull) = (&geo.jrow, &geo.kfull);
    let mut e = geo.e.clone();
    let dim = e.nrows() - 1;
    let contacts: Vec<Contact> = rows.iter().map(|&i| all[i].clone()).collect();
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    let lam0 = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| c.normal.dot(&c.impulse)));
    let u = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| rel(b, c) + c.bias));
    let u_free = &u - jrow * (kfull * (jrow.transpose() * &lam0));
    let h = -u_free;
    for i in 0..n {
        e[(dim, i)] = h[i];
    }
    let mut f = DVector::<f64>::zeros(dim + 1);
    f[dim] = 1.;
    let mut iters = 0;
    let cap = 3 * (dim + 1);
    let mut warm: Vec<usize> = (0..n).filter(|&i| lam0[i] > 0.).collect();
    if warm.len() > dim + 1 {
        warm.sort_by(|&x, &y| lam0[y].partial_cmp(&lam0[x]).unwrap_or(std::cmp::Ordering::Equal));
        warm.truncate(dim + 1);
        warm.sort_unstable();
    }
    let t_nnls = std::time::Instant::now();
    let (z, capped) = nnls(&e, &f, cap, &mut iters, if warm_on() { &warm } else { &[] });
    let t_nnls = t_nnls.elapsed().as_secs_f64();
    let denom = 1. - h.dot(&z);
    let lam = &z / denom;
    let ok_denom = denom.is_finite() && denom > 1e-12;
    let finite = lam.iter().all(|x| x.is_finite());
    // Primal feasibility of the (possibly capped) iterate.
    let viol = if ok_denom && finite {
        let w = kfull * (jrow.transpose() * &lam);
        let unew = jrow * &w - &h;
        let scale = u.amax().max(1e-12);
        unew.iter().fold(0f64, |m, x| m.max((-x).max(0.))) / scale
    } else {
        f64::INFINITY
    };
    let apply = ok_denom && finite && (!capped || viol <= 1e-6);
    STATS.with(|s| {
        let mut s = s.borrow_mut();
        s.solves += 1;
        s.nnls_s += t_nnls;
        s.total_s += t_start.elapsed().as_secs_f64();
        s.iters += iters as u64;
        s.max_iters = s.max_iters.max(iters as u64);
        if !ok_denom {
            s.infeasible += 1;
        } else if !finite {
            s.nonfinite += 1;
        } else if capped {
            if apply { s.capped_applied += 1 } else { s.capped_skipped += 1 }
        }
        if stats && s.solves % 1000 == 0 {
            report(&s);
        }
    });
    if !apply {
        return;
    }
    for i in 0..n {
        let d = lam[i] - lam0[i];
        if d != 0. {
            let delta = contacts[i].normal * d;
            all[rows[i]].apply(b, delta);
            all[rows[i]].impulse += delta;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::{Matrix3, Vector3};
    #[test]
    fn incremental_nnls_matches_dense() {
        let mut seed = 12345u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1. };
        for trial in 0..50 {
            let (r, m) = (7 + trial % 13, 20 + 7 * trial);
            let e = DMatrix::<f64>::from_fn(r, m, |_, _| rnd());
            let f = DVector::<f64>::from_fn(r, |_, _| rnd());
            let (mut i1, mut i2) = (0, 0);
            let (z1, c1) = nnls(&e, &f, 10_000, &mut i1, &[]);
            let (z2, c2) = nnls_dense(&e, &f, 10_000, &mut i2, &[]);
            assert!(!c1 && !c2);
            let (r1, r2) = ((&e * &z1 - &f).norm(), (&e * &z2 - &f).norm());
            assert!((r1 - r2).abs() <= 1e-9 * (1. + r2), "trial {trial}: {r1} vs {r2}");
            assert!(z1.iter().all(|x| *x >= 0.));
        }
    }
    fn rss_bytes() -> u64 {
        let s = std::fs::read_to_string("/proc/self/statm").unwrap();
        s.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 4096
    }
    /// 1e5 table rows on one falling body: memory stays O(n * 6k) (no n x n
    /// Gram), the result is primal-feasible and stops the fall.
    #[test]
    fn qp_block_1e5_rows_bounded_memory() {
        let n = 100_000;
        let mut b = vec![
            Body { velocity: Vector3::zeros(), spin: Vector3::zeros(), inverse_mass: 0., inverse_inertia: Matrix3::zeros() },
            Body { velocity: Vector3::new(0., 0., -1.), spin: Vector3::zeros(), inverse_mass: 1., inverse_inertia: Matrix3::identity() * 0.1 },
        ];
        let mut all: Vec<Contact> = (0..n)
            .map(|i| {
                let a = i as f64 * 0.618;
                let arm = Vector3::new(a.cos() * 8., a.sin() * 8., -5.);
                Contact { pair: [0, 1], arms: [Vector3::zeros(), arm], normal: Vector3::z(), friction: 0.5, impulse: Vector3::zeros(), bias: 0. }
            })
            .collect();
        let rows: Vec<usize> = (0..n).collect();
        let before = rss_bytes();
        solve(&mut b, &mut all, &rows, false);
        let grown = rss_bytes().saturating_sub(before);
        // Dense n x n would be 80 GB; O(n * 7) f64 matrices are ~ tens of MB.
        assert!(grown < 512 << 20, "RSS grew {} MB", grown >> 20);
        assert!(b[1].velocity.z.abs() < 1e-6, "vz {}", b[1].velocity.z);
        assert!(all.iter().all(|c| c.impulse.z >= 0.));
    }
}
