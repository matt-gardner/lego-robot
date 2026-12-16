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
thread_local! { static FALLBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }

/// Totals line for LEGOPHYS_BLOCK_STATS (printed every 1000 solves and by callers).
fn report(s: &Stats) {
    eprintln!(
        "BLOCKQPSTATS solves {} mean_iters {:.2} max_iters {} capped_applied {} capped_skipped {} infeasible {} nonfinite {} mass_not_spd {} dense_fallbacks {} nnls_s {:.3} stage2_s {:.3} s2_skipped {} total_s {:.3}",
        s.solves, s.iters as f64 / s.solves.max(1) as f64, s.max_iters, s.capped_applied, s.capped_skipped, s.infeasible, s.nonfinite, s.mass_not_spd, FALLBACKS.with(|c| c.get()), s.nnls_s, S2T.with(|c| c.get()), S2SKIP.with(|c| c.get()), s.total_s
    );
}

/// Incremental QR factor of E_P (Givens updates, explicit Q): E_P = Q R with
/// Q r x r orthogonal, R upper-triangular over the ordered passive columns
/// `cols`; qtf = Q^T f. Same conditioning as a fresh QR (not squared).
struct Factor {
    q: DMatrix<f64>,
    r: DMatrix<f64>,
    qtf: DVector<f64>,
    cols: Vec<usize>,
}
impl Factor {
    fn new(cap: usize, f: &DVector<f64>) -> Self {
        Factor { q: DMatrix::identity(cap, cap), r: DMatrix::zeros(cap, cap), qtf: f.clone(), cols: Vec::with_capacity(cap) }
    }
    /// Rotate rows a, b (a = b - 1 or any pair) of the Q^T-space by (c, s).
    fn rot(&mut self, a: usize, b: usize, c: f64, s: f64, rcol0: usize) {
        let nr = self.r.ncols();
        for t in rcol0..nr {
            let (x, y) = (self.r[(a, t)], self.r[(b, t)]);
            self.r[(a, t)] = c * x + s * y;
            self.r[(b, t)] = -s * x + c * y;
        }
        let (x, y) = (self.qtf[a], self.qtf[b]);
        self.qtf[a] = c * x + s * y;
        self.qtf[b] = -s * x + c * y;
        for t in 0..self.q.nrows() {
            let (x, y) = (self.q[(t, a)], self.q[(t, b)]);
            self.q[(t, a)] = c * x + s * y;
            self.q[(t, b)] = -s * x + c * y;
        }
    }
    fn add(&mut self, e: &DMatrix<f64>, j: usize) -> bool {
        let p = self.cols.len();
        let rr = self.r.nrows();
        if p >= rr {
            return false;
        }
        let ej = e.column(j);
        let v = self.q.transpose() * ej;
        for k in 0..rr {
            self.r[(k, p)] = v[k];
        }
        // Zero entries p+1.. of the new column with Givens from the bottom.
        for k in (p + 1..rr).rev() {
            let (a, b) = (self.r[(k - 1, p)], self.r[(k, p)]);
            if b == 0. {
                continue;
            }
            let h = a.hypot(b);
            self.rot(k - 1, k, a / h, b / h, p);
        }
        if !(self.r[(p, p)].abs() > 1e-12 * ej.norm().max(1e-300)) {
            for k in 0..rr {
                self.r[(k, p)] = 0.;
            }
            return false;
        }
        self.cols.push(j);
        true
    }
    fn remove(&mut self, pos: usize) {
        let p = self.cols.len();
        let rr = self.r.nrows();
        for c in pos..p - 1 {
            for t in 0..rr {
                self.r[(t, c)] = self.r[(t, c + 1)];
            }
        }
        for t in 0..rr {
            self.r[(t, p - 1)] = 0.;
        }
        for k in pos..p - 1 {
            let (a, b) = (self.r[(k, k)], self.r[(k + 1, k)]);
            if b == 0. {
                continue;
            }
            let h = a.hypot(b);
            self.rot(k, k + 1, a / h, b / h, k);
        }
        self.cols.remove(pos);
    }
    /// LS solution on the passive set: R_P s = (Q^T f)[0..p].
    fn solve(&self, _g: &DVector<f64>) -> Vec<f64> {
        let p = self.cols.len();
        let mut s = vec![0.; p];
        for k in (0..p).rev() {
            let mut v = self.qtf[k];
            for t in k + 1..p {
                v -= self.r[(k, t)] * s[t];
            }
            s[k] = v / self.r[(k, k)];
        }
        s
    }
}
struct FactorOld {
    r: DMatrix<f64>,
    cols: Vec<usize>,
}
#[allow(dead_code)]
impl FactorOld {
    fn new(cap: usize) -> Self {
        FactorOld { r: DMatrix::zeros(cap, cap), cols: Vec::with_capacity(cap) }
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
        if !(d2 > 1e-10 * nn.max(1e-300)) {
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

thread_local! {
    static DVLOGN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static RAWDV: std::cell::Cell<f64> = const { std::cell::Cell::new(0.) };
    static TRIPREJ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static S2SKIP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static GIFAIL: std::cell::RefCell<[u64; 3]> = const { std::cell::RefCell::new([0; 3]) };
    static S2T: std::cell::Cell<f64> = const { std::cell::Cell::new(0.) };
    static TRIP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static KKT: std::cell::RefCell<(u64, u64)> = const { std::cell::RefCell::new((0, 0)) };
    static EQ: std::cell::RefCell<(u64, u64, u64, f64, f64)> = const { std::cell::RefCell::new((0, 0, 0, 0., 0.)) };
}
fn stage2_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_QP_STAGE2_OFF").is_none())
}
/// LEGOPHYS_BLOCK_QP_NNLS=dense|inc forces the stage-one NNLS variant.
fn nnls_variant() -> u8 {
    static S: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("LEGOPHYS_BLOCK_QP_NNLS").ok().as_deref() {
        Some("dense") => 1,
        Some("inc") => 2,
        Some("gi") => 3,
        Some("auto") => 0,
        _ => 3,
    })
}
thread_local! {
    static S2: std::cell::RefCell<(u64, u64, u64, f64, f64)> = const { std::cell::RefCell::new((0, 0, 0, 0., 0.)) };
}
/// Stage two (canonical multipliers): lambda = argmin |lambda - lambda_old|^2
/// over lambda >= 0, lambda_i = 0 off the active set A of w*, with
/// J_A^T lambda = J_A^T lambda* (same generalised impulse, hence same w*).
/// Dual: lambda = max(0, lambda_old + G mu), G = J_A (|A| x 6k); semismooth
/// Newton on mu (6k unknowns) with backtracking; capped, falls back to lambda*.
fn canonical(jrow: &DMatrix<f64>, kfull: &DMatrix<f64>, h: &DVector<f64>, lam_star: &DVector<f64>, lam_old: &DVector<f64>) -> DVector<f64> {
    let n = lam_star.len();
    let dim = jrow.ncols();
    let w = kfull * (jrow.transpose() * lam_star);
    let slack = jrow * &w - h; // J w + u_free >= 0
    let old = std::env::var("LEGOPHYS_BLOCK_QP_STAGE2").ok().as_deref() == Some("old");
    let act: Vec<usize> = if old {
        let scale = slack.amax().max(h.amax()).max(1e-12);
        (0..n).filter(|&i| slack[i] <= 1e-9 * scale || lam_star[i] > 0.).collect()
    } else {
        let wn = w.norm();
        (0..n).filter(|&i| lam_star[i] > 0. || slack[i] <= 1e-9 * (jrow.row(i).norm() * wn + h[i].abs())).collect()
    };
    let g = DMatrix::<f64>::from_fn(act.len(), dim, |r, c| jrow[(act[r], c)]);
    let la = DVector::<f64>::from_fn(act.len(), |r, _| lam_star[act[r]]);
    // Exact skip: A is exactly the GI active set (no extra zero-slack rows)
    // and GI never activates a dependent row, so G_A has full row rank and
    // G_A^T lambda = c has the unique solution lambda* (LEGOPHYS_BLOCK_QP_S2_NOSKIP=1 disables).
    let mut act = act;
    let mut g = g;
    let mut la = la;
    // Exact restriction to the dependent rows: lambda_i is unique on A iff
    // e_i lies in range(G_A), i.e. leverage |U_r(i,:)|^2 = 1. Only rows in
    // the support of null(G_A^T) (leverage < 1) are re-solved; the rest keep
    // lambda*. Empty set = skip. LEGOPHYS_BLOCK_QP_S2_NOSKIP=1 disables.
    let mut fixed_rest = false;
    if !old && nnls_variant() == 3 && std::env::var_os("LEGOPHYS_BLOCK_QP_S2_NOSKIP").is_none() && !act.is_empty() {
        let svd = g.clone().svd(true, false);
        let uu = svd.u.as_ref().unwrap();
        let smax = svd.singular_values.max().max(1e-300);
        let keep: Vec<usize> = (0..svd.singular_values.len()).filter(|&i| svd.singular_values[i] > 1e-10 * smax).collect();
        let free: Vec<usize> = (0..act.len())
            .filter(|&r| keep.iter().map(|&c| uu[(r, c)] * uu[(r, c)]).sum::<f64>() < 1. - 1e-9)
            .collect();
        if free.is_empty() {
            S2SKIP.with(|c| c.set(c.get() + 1));
            return lam_star.clone();
        }
        if free.len() < act.len() {
            act = free.iter().map(|&r| act[r]).collect();
            g = DMatrix::<f64>::from_fn(act.len(), dim, |r, c| jrow[(act[r], c)]);
            la = DVector::<f64>::from_fn(act.len(), |r, _| lam_star[act[r]]);
            fixed_rest = true;
        }
    }
    let _ = fixed_rest;
    // Default: history-free min-norm multipliers (lambda_ref = 0); "old": closest to lambda_old.
    let l0 = DVector::<f64>::from_fn(act.len(), |r, _| if old { lam_old[act[r]].max(0.) } else { 0. });
    let c = g.transpose() * &la;
    let cn = c.norm().max(1e-300);
    // Roundoff scale of G^T lambda: max row norm of G.
    let gabs = (0..g.nrows()).map(|r| g.row(r).norm()).fold(0f64, f64::max);
    let resid = |mu: &DVector<f64>| -> (DVector<f64>, DVector<f64>) {
        let lam = (&l0 + &g * mu).map(|x| x.max(0.));
        let f = g.transpose() * &lam - &c;
        (lam, f)
    };
    let mut mu = DVector::<f64>::zeros(dim);
    if !old && act.len() > 0 {
        // Start where G mu ~ lambda* so the active pattern is nonempty.
        if let Ok(m0) = g.clone().svd(true, true).solve(&la, 1e-12) { mu = m0; }
    }
    let (mut lam, mut f) = resid(&mu);
    let mut ok = false;
    let mut it = 0;
    let s2mode = std::env::var("LEGOPHYS_BLOCK_QP_STAGE2").ok();
    if !old && s2mode.as_deref() == Some("null") {
        // Null-space form (no equalities): lambda = P lam* + N y with
        // P = projector onto range(G), N orthonormal basis of null(G^T);
        // min |y|^2 s.t. N y >= -P lam*. Feasible (y = N^T lam*), strictly convex.
        let k = act.len();
        let mut gi_it = 0;
        let svd = g.clone().svd(true, false);
        let uu = svd.u.as_ref().unwrap();
        let smax = svd.singular_values.max().max(1e-300);
        let keep: Vec<usize> = (0..svd.singular_values.len()).filter(|&i| svd.singular_values[i] > 1e-10 * smax).collect();
        let ur = DMatrix::<f64>::from_fn(k, keep.len(), |r, c| uu[(r, keep[c])]);
        let pl = &ur * (ur.transpose() * &la);
        let m = k - keep.len();
        let solved = if m == 0 {
            Some(pl.clone())
        } else {
            let proj = DMatrix::<f64>::identity(k, k) - &ur * ur.transpose();
            let ps = proj.svd(true, false);
            let pu = ps.u.as_ref().unwrap();
            let mut idx: Vec<usize> = (0..k).collect();
            idx.sort_by(|&x, &y| ps.singular_values[y].partial_cmp(&ps.singular_values[x]).unwrap_or(std::cmp::Ordering::Equal));
            let nb = DMatrix::<f64>::from_fn(k, m, |r, c| pu[(r, idx[c])]);
            let mut gi_it2 = 0;
            let res = gi_w(&nb, &(-&pl), 50 * (m + k), &mut gi_it2, 1e-8, &[]).map(|mu| &pl + &nb * (nb.transpose() * mu));
            gi_it = gi_it2;
            res
        };
        if let Some(vv) = solved {
            lam = vv.map(|x| x.max(0.));
            f = g.transpose() * &lam - &c;
            ok = true;
        }
        it = gi_it;
    }
    if !old && s2mode.as_deref() != Some("newton") && s2mode.as_deref() != Some("null") && act.len() <= 1024 {
        let k = act.len();
        let mut a2 = DMatrix::<f64>::zeros(dim + k, k);
        a2.view_mut((0, 0), (dim, k)).copy_from(&g.transpose());
        for r in 0..k { a2[(dim + r, r)] = 1.; }
        let mut h2 = DVector::<f64>::zeros(dim + k);
        h2.rows_mut(0, dim).copy_from(&c);
        let mut gi_it = 0;
        let s2zt: f64 = std::env::var("LEGOPHYS_BLOCK_QP_S2_ZT").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-8);
        if let Some((_, vv)) = gi_core(&a2, &h2, dim, 50 * (dim + k), &mut gi_it, s2zt, &[]) {
            // GI enforces lambda >= -tol; clip roundoff.
            lam = vv.map(|x| x.max(0.));
            f = g.transpose() * &lam - &c;
            ok = true;
        }
        it = gi_it;
    }
    while !ok && it < 100 {
        it += 1;
        if f.norm() <= (1e-8 * cn).max(1e-12 * gabs * lam.norm()) {
            ok = true;
            break;
        }
        let pos: Vec<usize> = (0..lam.len()).filter(|&r| lam[r] > 0.).collect();
        let gp = DMatrix::<f64>::from_fn(pos.len(), dim, |r, c| g[(pos[r], c)]);
        let mut jac = gp.transpose() * &gp;
        let tr = jac.trace().max(1e-300);
        for d in 0..dim { jac[(d, d)] += 1e-13 * tr; }
        let step = match jac.clone().cholesky() {
            Some(ch) => ch.solve(&(-&f)),
            None => { let Ok(s) = jac.svd(true, true).solve(&(-&f), 1e-12) else { break }; s }
        };
        let phi = |l: &DVector<f64>, m_: &DVector<f64>| 0.5 * l.norm_squared() - c.dot(m_);
        let (p0, mut t) = (phi(&lam, &mu), 1.);
        let slope = f.dot(&step);
        let mut improved = false;
        for _ in 0..40 {
            let cand = &mu + &step * t;
            let (l2, f2) = resid(&cand);
            if phi(&l2, &cand) <= p0 + 1e-4 * t * slope {
                mu = cand;
                lam = l2;
                f = f2;
                improved = true;
                break;
            }
            t *= 0.5;
        }
        if !improved {
            break;
        }
    }
    let mut out = lam_star.clone();
    let use_star = !ok || !lam.iter().all(|x| x.is_finite());
    if use_star {
        out.copy_from(lam_star);
    } else {
        for (r, &i) in act.iter().enumerate() {
            out[i] = lam[r];
        }
    }
    if crate::block_stats_pub() {
        let wout = kfull * (jrow.transpose() * &out);
        let cons = (&wout - &w).norm() / w.norm().max(1e-300);
        let dold = (&out - lam_old).norm();
        S2.with(|s| {
            let mut s = s.borrow_mut();
            s.0 += 1;
            if use_star { s.1 += 1 }
            s.2 += it as u64;
            s.3 = s.3.max(cons);
            s.4 += dold;
            if s.0 % 1000 == 0 {
                eprintln!("BLOCKQPSTAGE2 solves {} fallback {} mean_newton {:.2} max_w_consistency {:.2e} mean_dlam_old {:.3e} gifail cap/inf/add {:?}",
                          s.0, s.1, s.2 as f64 / s.0 as f64, s.3, s.4 / s.0 as f64, GIFAIL.with(|c| *c.borrow()));
            }
        });
    }
    out
}

/// Lawson-Hanson NNLS: min |E z - f|, z >= 0 (E is r x m with small r).
/// Returns (z, hit_cap). Each inner step counts one iteration. Memory
/// O(r*m); the passive-set factor is updated incrementally (O(r^2) per
/// add/remove instead of a fresh factorisation).
fn nnls(e: &DMatrix<f64>, f: &DVector<f64>, cap: usize, iters: &mut usize, warm: &[usize]) -> (DVector<f64>, bool) {
    let warm_in = warm;
    let m = e.ncols();
    let mut z = DVector::<f64>::zeros(m);
    let mut passive = vec![false; m];
    let tol = 1e-12 * e.amax().max(1e-300) * (m as f64);
    let cn: Vec<f64> = (0..m).map(|j| e.column(j).norm().max(1e-300)).collect();
    let fnorm = f.norm();
    let g = e.transpose() * f;
    let mut blocked = vec![false; m];
    let mut fac = Factor::new(e.nrows(), f);
    if !warm.is_empty() {
        *iters += 1;
        // Dependent warm columns are left out (QR is exact on the rest).
        for &i in warm {
            let _ = fac.add(e, i);
        }
        let s = fac.solve(&g);
        if s.iter().all(|x| *x > 0.) {
            for (c, &i) in fac.cols.iter().enumerate() {
                z[i] = s[c];
                passive[i] = true;
            }
        } else {
            fac = Factor::new(e.nrows(), f);
        }
    }
    if false {
        *iters += 1;
        // Warm start: min-norm LS (SVD) on the whole previous support. If it is
        // strictly positive and KKT-optimal, return it (temporal coherence of
        // the possibly non-unique multipliers); otherwise solve incrementally
        // from cold.
        let ep = DMatrix::<f64>::from_fn(e.nrows(), warm.len(), |r, c| e[(r, warm[c])]);
        if let Ok(s) = ep.svd(true, true).solve(f, 1e-14) {
            if s.iter().all(|x| *x > 0.) {
                let mut zw = DVector::<f64>::zeros(m);
                for (c, &i) in warm.iter().enumerate() {
                    zw[i] = s[c];
                }
                let w = e.transpose() * (f - e * &zw);
                if (0..m).all(|j| zw[j] > 0. || w[j] <= tol) {
                    return (zw, false);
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
        let w = e.transpose() * &ez;
        // Scale-relative dual test: w_j = E_j'r is compared with |E_j||r|, so
        // near-feasible problems (|r| tiny) are not declared optimal early.
        let rn = ez.norm();
        let mut best: Option<(usize, f64)> = None;
        for j in 0..m {
            let tj = 1e-12 * cn[j] * rn + 1e-14 * cn[j] * fnorm;
            if !passive[j] && !blocked[j] && w[j] > tj && best.is_none_or(|(_, v)| w[j] / cn[j] > v) {
                best = Some((j, w[j] / cn[j]));
            }
        }
        let Some((j, _)) = best else { return (z, false) };
        if !fac.add(e, j) {
            // Numerically dependent on the passive columns: an exact exchange
            // is needed; redo this solve with the dense (SVD) version.
            let _ = blocked[j];
            FALLBACKS.with(|c| c.set(c.get() + 1));
            return nnls_dense(e, f, cap, iters, warm_in);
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
            let mut blk = usize::MAX;
            for (c, &i) in fac.cols.iter().enumerate() {
                if s[c] <= 0. {
                    let a = if z[i] > 0. { z[i] / (z[i] - s[c]) } else { 0. };
                    if a < alpha { alpha = a; blk = i; }
                }
            }
            let cols = fac.cols.clone();
            for (c, &i) in cols.iter().enumerate() {
                z[i] += alpha * (s[c] - z[i]);
            }
            if blk != usize::MAX { z[blk] = 0.; }
            // Remove only columns driven to (or through) zero: an absolute
            // threshold here wrongly drops legitimately tiny multipliers
            // (z scales with 1 - h'z, often ~1e-5).
            for &i in cols.iter().rev() {
                if z[i] <= 0. {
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
    let _ = tol;
    let cn: Vec<f64> = (0..m).map(|j| e.column(j).norm().max(1e-300)).collect();
    let fnorm = f.norm();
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
        let w = e.transpose() * &ez;
        let rn = ez.norm();
        let mut best: Option<(usize, f64)> = None;
        for j in 0..m {
            if !passive[j] && w[j] > 1e-12 * cn[j] * rn + 1e-14 * cn[j] * fnorm && best.is_none_or(|(_, v)| w[j] / cn[j] > v) {
                best = Some((j, w[j] / cn[j]));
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
            let mut blk = usize::MAX;
            for (c, &i) in p.iter().enumerate() {
                if s[c] <= 0. {
                    let a = if z[i] > 0. { z[i] / (z[i] - s[c]) } else { 0. };
                    if a < alpha { alpha = a; blk = i; }
                }
            }
            for (c, &i) in p.iter().enumerate() {
                z[i] += alpha * (s[c] - z[i]);
                if i == blk || z[i] <= 0. {
                    z[i] = 0.;
                    passive[i] = false;
                }
            }
        }
    }
}

fn gi_warm() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_QP_GI_COLD").is_none())
}
fn gi_zt() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK_QP_GI_ZT").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-8))
}
#[allow(dead_code)]
/// Goldfarb–Idnani dual active-set QP with identity Hessian:
/// min ½|v|² s.t. a_i·v ≥ h_i. Returns multipliers (n) or None if infeasible/capped.
/// The active set stays linearly independent (dependent constraints are never added).
fn gi(a: &DMatrix<f64>, h: &DVector<f64>, cap: usize, iters: &mut usize) -> Option<DVector<f64>> {
    gi_z(a, h, cap, iters, gi_zt())
}
fn gi_z(a: &DMatrix<f64>, h: &DVector<f64>, cap: usize, iters: &mut usize, zt: f64) -> Option<DVector<f64>> {
    gi_w(a, h, cap, iters, zt, &[])
}
/// Warm start: equality-QP on the (independent subset of the) previous
/// support; if its multipliers are > 0 it is a valid dual-feasible GI state.
fn gi_w(a: &DMatrix<f64>, h: &DVector<f64>, cap: usize, iters: &mut usize, zt: f64, warm: &[usize]) -> Option<DVector<f64>> {
    gi_core(a, h, 0, cap, iters, zt, warm).map(|(l, _)| l)
}
/// Rows 0..neq of `a` are equalities (added first, never dropped; dependent
/// ones are skipped, assumed consistent). Returns (multipliers, primal v).
fn gi_core(a: &DMatrix<f64>, h: &DVector<f64>, neq: usize, cap: usize, iters: &mut usize, zt: f64, warm: &[usize]) -> Option<(DVector<f64>, DVector<f64>)> {
    let (n, dim) = (a.nrows(), a.ncols());
    let at = &a.transpose();
    let mut fac = Factor::new(dim, &DVector::<f64>::zeros(dim));
    let an: Vec<f64> = (0..n).map(|i| a.row(i).norm().max(1e-300)).collect();
    let mut v = DVector::<f64>::zeros(dim);
    let mut act: Vec<usize> = Vec::new();
    let mut u: Vec<f64> = Vec::new();
    let mut in_act = vec![false; n];
    let mut skipped: Vec<usize> = Vec::new();
    if !warm.is_empty() {
        *iters += 1;
        let mut f2 = Factor::new(dim, &DVector::<f64>::zeros(dim));
        for &i in warm {
            if f2.cols.len() < dim {
                // Same acceptance as the GI loop: null-space component > zt |a_i|.
                let qtn = f2.q.transpose() * a.row(i).transpose();
                let k = f2.cols.len();
                let zn = qtn.rows(k, dim - k).norm();
                if zn > zt * an[i] { let _ = f2.add(at, i); }
            }
        }
        let k = f2.cols.len();
        if k > 0 {
            let r = f2.r.view((0, 0), (k, k)).into_owned();
            let hw = DVector::<f64>::from_fn(k, |c, _| h[f2.cols[c]]);
            if let Some(y) = r.transpose().solve_lower_triangular(&hw) {
                if let Some(uu) = r.solve_upper_triangular(&y) {
                    if uu.iter().all(|x| *x > 0. && x.is_finite()) {
                        v = f2.q.columns(0, k) * &y;
                        act = f2.cols.clone();
                        u = uu.iter().copied().collect();
                        for &i in &act { in_act[i] = true; }
                        fac = f2;
                    }
                }
            }
        }
    }
    for i in 0..neq {
        in_act[i] = true;
        let sgn = if a.row(i).dot(&v.transpose()) - h[i] < 0. { 1. } else { -1. };
        let np = a.row(i).transpose() * sgn;
        let k = act.len();
        let qtn = fac.q.transpose() * &np;
        let mut z = DVector::<f64>::zeros(dim);
        for c in k..dim {
            z.axpy(qtn[c], &fac.q.column(c), 1.);
        }
        if !(z.norm() > zt * an[i]) { continue; }
        let r = if k == 0 { DVector::<f64>::zeros(0) } else {
            fac.r.view((0, 0), (k, k)).into_owned().solve_upper_triangular(&qtn.rows(0, k).into_owned())?
        };
        let sp = sgn * (a.row(i).dot(&v.transpose()) - h[i]);
        let t = -sp / z.dot(&np);
        for c in 0..k { u[c] -= t * r[c]; }
        v.axpy(t, &z, 1.);
        if !fac.add(at, i) { continue; }
        act.push(i);
        u.push(t * sgn);
    }
    loop {
        let s = a * &v - h;
        let vn = v.norm();
        let mut best: Option<(usize, f64)> = None;
        for i in 0..n {
            let tol = (if neq > 0 { 1e-9 } else { 1e-12 }) * (an[i] * vn + h[i].abs()) + 1e-300;
            if !in_act[i] && s[i] < -tol {
                let sc = s[i] / an[i];
                if best.is_none_or(|(_, b)| sc < b) { best = Some((i, sc)); }
            }
        }
        let Some((p, _)) = best else {
            let mut lam = DVector::<f64>::zeros(n);
            for (c, &i) in act.iter().enumerate() { lam[i] = u[c]; }
            return Some((lam, v));
        };
        let np = a.row(p).transpose();
        let mut up = 0.;
        loop {
            *iters += 1;
            if *iters > cap { GIFAIL.with(|c| c.borrow_mut()[0] += 1); return None; }
            let k = act.len();
            let qtn = fac.q.transpose() * &np;
            let mut z = DVector::<f64>::zeros(dim);
            for c in k..dim {
                z.axpy(qtn[c], &fac.q.column(c), 1.);
            }
            let r = if k == 0 {
                DVector::<f64>::zeros(0)
            } else {
                fac.r.view((0, 0), (k, k)).into_owned().solve_upper_triangular(&qtn.rows(0, k).into_owned())?
            };
            let sp = a.row(p).dot(&v.transpose()) - h[p];
            let zn = z.dot(&np);
            let t1 = if z.norm() > zt * an[p] { -sp / zn } else { f64::INFINITY };
            let (mut t2, mut kd) = (f64::INFINITY, usize::MAX);
            for c in 0..k {
                if r[c] > 0. && act[c] >= neq {
                    let t = u[c] / r[c];
                    if t < t2 { t2 = t; kd = c; }
                }
            }
            let t = t1.min(t2);
            if !t.is_finite() {
                // p is (numerically) dependent on the active set with no
                // droppable multiplier: accept roundoff-level violations.
                if false && neq > 0 && up == 0. && sp.abs() <= 1e-7 * v.amax() { in_act[p] = true; skipped.push(p); break; }
                if false && up == 0. && sp.abs() <= 1e-8 * (an[p] * v.norm() + h[p].abs()) { in_act[p] = true; skipped.push(p); break; }
                GIFAIL.with(|c| c.borrow_mut()[1] += 1); return None;
            }
            for c in 0..k { u[c] -= t * r[c]; }
            up += t;
            if t1.is_finite() { v.axpy(t, &z, 1.); }
            if t1 <= t2 {
                if !fac.add(at, p) { GIFAIL.with(|c| c.borrow_mut()[2] += 1); return None; }
                act.push(p);
                u.push(up);
                in_act[p] = true;
                break;
            }
            fac.remove(kd);
            in_act[act[kd]] = false;
            act.remove(kd);
            u.remove(kd);
        }
    }
}

struct Geo {
    jrow: DMatrix<f64>,
    kfull: DMatrix<f64>,
    a: DMatrix<f64>,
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
    Some(Geo { jrow, kfull, e, a })
}

pub(crate) fn solve(b: &mut [Body], all: &mut [Contact], rows: &[usize], stats: bool) {
    let n = rows.len();
    if n == 0 {
        return;
    }
    let t_start = std::time::Instant::now();
    let geo = GEO.with(|g| {
        let mut g = g.borrow_mut();
        if crate::env_flag!("LEGOPHYS_BLOCK_QP_NOGEOCACHE") { g.clear(); }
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
    let u = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| rel(b, c) + if crate::env_flag!("LEGOPHYS_BLOCK_QP_NOBIAS") { 0. } else { c.bias }));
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
    // Small systems (k <= 8 bodies): dense SVD-backed NNLS (its min-norm warm
    // start keeps the non-unique multipliers temporally coherent); larger:
    // incremental QR (O(r^2) per update).
    let solver = match nnls_variant() {
        1 => nnls_dense,
        2 => nnls,
        _ => if std::env::var_os("LEGOPHYS_BLOCK_QP_DENSE").is_some() || dim <= 48 { nnls_dense } else { nnls },
    };
    let (z, capped) = if nnls_variant() == 3 {
        match gi_w(&geo.a, &h, 50 * (dim + n), &mut iters, gi_zt(), if gi_warm() { &warm } else { &[] }) {
            Some(l) => (l, false),
            None => (DVector::<f64>::from_element(n, f64::NAN), true),
        }
    } else { solver(&e, &f, cap, &mut iters, if warm_on() { &warm } else { &[] }) };
    if std::env::var_os("LEGOPHYS_BLOCK_QP_CMP").is_some() {
        let mut i2 = 0;
        let (z2, c2) = nnls_dense(&e, &f, cap, &mut i2, if warm_on() { &warm } else { &[] });
        let (r1, r2) = ((&e * &z - &f).norm(), (&e * &z2 - &f).norm());
        if (r1 - r2).abs() > 1e-9 * (1. + r2) || capped != c2 {
            eprintln!("QPCMP n {n} dim {dim} inc_res {r1:.6e} dense_res {r2:.6e} capped {capped} {c2} iters {iters} {i2} warm {}", warm.len());
        }
    }
    let t_nnls = t_nnls.elapsed().as_secs_f64();
    let denom = if nnls_variant() == 3 { if capped { f64::NAN } else { 1. } } else { 1. - h.dot(&z) };
    if std::env::var_os("LEGOPHYS_BLOCK_QP_EQUIV").is_some() && denom.is_finite() && denom > 1e-12 {
        // Per-solve equivalence on identical inputs: dense vs incremental stage one, each
        // followed by stage two; compare w* and the canonical lambda.
        let run = |dense: bool| -> Option<(DVector<f64>, DVector<f64>)> {
            let mut it = 0;
            let ref_zt: Option<f64> = std::env::var("LEGOPHYS_BLOCK_QP_EQUIV_REF_ZT").ok().and_then(|s| s.parse().ok());
            if (!dense && nnls_variant() == 3) || (dense && ref_zt.is_some()) {
                let ls = gi_w(&geo.a, &h, 50 * (dim + n), &mut it, if dense { ref_zt.unwrap() } else { gi_zt() }, if !dense && gi_warm() { &warm } else { &[] })?;
                // KKT for GI: primal feasibility, complementarity
                let w = kfull * (jrow.transpose() * &ls);
                let sl = jrow * &w - &h;
                let sc = h.amax().max(1e-300);
                let bad = (0..n).any(|i| sl[i] < -1e-9 * sc || (ls[i] > 0. && sl[i].abs() > 1e-9 * sc) || ls[i] < 0.);
                if bad { KKT.with(|k| { let mut k = k.borrow_mut(); if dense { k.0 += 1 } else { k.1 += 1 } }); }
                return Some((w, canonical(jrow, kfull, &h, &ls, &lam0)));
            }
            let (zz, cc) = if dense { nnls_dense(&e, &f, cap, &mut it, &warm) } else { nnls(&e, &f, cap, &mut it, &warm) };
            {
                let r = &f - &e * &zz;
                let wd = e.transpose() * &r;
                let tolk = 1e-10 * e.amax() * r.norm().max(1e-300);
                let viol = (0..zz.len()).filter(|&j| zz[j] <= 0. && wd[j] > tolk).count();
                let pass_opt = (0..zz.len()).filter(|&j| zz[j] > 0.).map(|j| wd[j].abs()).fold(0f64, f64::max);
                if viol > 0 || pass_opt > tolk * 10. {
                    KKT.with(|k| { let mut k = k.borrow_mut(); if dense { k.0 += 1 } else { k.1 += 1 } });
                }
            }
            let dd = 1. - h.dot(&zz);
            if cc || !(dd > 1e-12) { return None; }
            let ls = &zz / dd;
            let w = kfull * (jrow.transpose() * &ls);
            if dense {
                let sl = jrow * &w - &h;
                let sc = h.amax().max(1e-300);
                let bad = (0..n).any(|i| sl[i] < -1e-9 * sc || (ls[i] > 0. && sl[i].abs() > 1e-9 * sc));
                if bad { KKT.with(|k| k.borrow_mut().0 += 1000); }
            }
            Some((w, canonical(jrow, kfull, &h, &ls, &lam0)))
        };
        if let (Some((w1, l1)), Some((w2, l2))) = (run(true), run(false)) {
            let dw = (&w1 - &w2).norm() / w1.norm().max(1e-300);
            let dl = (&l1 - &l2).norm() / l1.norm().max(1e-300);
            if dw > 1e-6 && std::env::var_os("LEGOPHYS_BLOCK_QP_EQUIV_O").is_some() {
                let mi = kfull.clone().try_inverse().unwrap();
                let (o1, o2) = (0.5 * w1.dot(&(&mi * &w1)), 0.5 * w2.dot(&(&mi * &w2)));
                let (s1, s2) = ((jrow * &w1 - &h).min(), (jrow * &w2 - &h).min());
                eprintln!("EQO dw {dw:.2e} obj dense {o1:.12e} gi {o2:.12e} minslack {s1:.3e} {s2:.3e} hmax {:.3e}", h.amax());
            }
            if dw > 1e-2 && std::env::var_os("LEGOPHYS_BLOCK_QP_EQUIV_V").is_some() {
                let mut i1 = 0; let mut i2 = 0;
                let (za, _) = nnls_dense(&e, &f, cap, &mut i1, &warm);
                let (zb, _) = nnls(&e, &f, cap, &mut i2, &warm);
                let (ra, rb) = (&e * &za - &f, &e * &zb - &f);
                eprintln!("EQV n {n} dim {dim} dw {dw:.2e} res {:.9e} {:.9e} dres {:.2e} dd {:.3e} {:.3e} nnz {} {} it {i1} {i2} warm {} svmin {:.2e}",
                    ra.norm(), rb.norm(), (&ra - &rb).norm(), -ra[dim], -rb[dim],
                    za.iter().filter(|x| **x > 0.).count(), zb.iter().filter(|x| **x > 0.).count(), warm.len(),
                    e.clone().svd(false, false).singular_values.min());
            }
            EQ.with(|s| {
                let mut s = s.borrow_mut();
                s.0 += 1;
                if dw > 1e-8 { s.1 += 1 }
                if dl > 1e-8 { s.2 += 1 }
                s.3 = s.3.max(dw);
                s.4 = s.4.max(dl);
                if s.0 % 1000 == 0 {
                    eprintln!("BLOCKQPEQUIV solves {} w_fail {} lam_fail {} max_dw {:.2e} max_dlam {:.2e} kkt_fail dense {} inc {}", s.0, s.1, s.2, s.3, s.4,
                              KKT.with(|k| k.borrow().0), KKT.with(|k| k.borrow().1));
                }
            });
        }
    }
    let lam = &z / denom;
    let t_s2 = std::time::Instant::now();
    let lam = if stage2_on() && denom.is_finite() && denom > 1e-12 { canonical(&jrow, kfull, &h, &lam, &lam0) } else { lam };
    S2T.with(|c| c.set(c.get() + t_s2.elapsed().as_secs_f64()));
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
    {
        let dl = &lam - &lam0;
        let dv = jrow * (kfull * (jrow.transpose() * &dl));
        let vpre: Vec<f64> = (0..n).map(|i| rel(b, &contacts[i])).collect();
        // Trip (B): a row at rest-ish (|v_n| < 0.1 pre) gets |dv_n| > 1, or
        // the post normal velocity exceeds 1 m/s on a row that was below it.
        let trip = (0..n).any(|i| (vpre[i].abs() < 0.1 && dv[i].abs() > 1.0) || ((vpre[i] + dv[i]).abs() > 1.0 && vpre[i].abs() <= 1.0));
        if dv.amax() > RAWDV.with(|c| c.get()) { RAWDV.with(|c| c.set(dv.amax())); }
        if std::env::var_os("LEGOPHYS_BLOCK_QP_DVLOG").is_some() && dv.amax() > 0.05 {
            let c = DVLOGN.with(|t| { let c = t.get() + 1; t.set(c); c });
            if c <= 60 {
                let imax = (0..n).max_by(|&x, &y| dv[x].abs().total_cmp(&dv[y].abs())).unwrap();
                let ct = &contacts[imax];
                eprintln!("DVLOG {c} solve {} n {n} dim {dim} max_dv {:.3e} row {imax} pair {:?} vpre {:.3e} lam0 {:.3e} lam {:.3e} bias {:.3e} max_vpre {:.3e}",
                    STATS.with(|s| s.borrow().solves), dv[imax], ct.pair, vpre[imax], lam0[imax], lam[imax], ct.bias, vpre.iter().fold(0f64, |m, x| m.max(x.abs())));
            }
        }
        if trip {
            let c = TRIP.with(|t| { let c = t.get() + 1; t.set(c); c });
            if c <= 20 || c % 1000 == 0 {
                eprintln!("BLOCKQPTRIP count {c} n {n} dim {dim} max_dv {:.3e} max_lam {:.3e} raw_max_dv_so_far {:.3e}", dv.amax(), lam.amax(), RAWDV.with(|c| c.get()));
            }
            if c == 1 && std::env::var_os("LEGOPHYS_BLOCK_QP_TRIP_DUMP").is_some() {
                for i in 0..n {
                    let ct = &contacts[i];
                    let tang = ct.impulse - ct.normal * ct.normal.dot(&ct.impulse);
                    eprintln!("TRIPROW {i} pair {:?} lam0 {:.4e} lam {:.4e} bias {:.4e} vpre {:.4e} dv {:.4e} tang {:.4e} fric {:.3} n {:?}",
                        ct.pair, lam0[i], lam[i], ct.bias, vpre[i], dv[i], tang.norm(), ct.friction, ct.normal.as_slice());
                }
            }
            if crate::env_flag!("LEGOPHYS_BLOCK_QP_TRIP_REJECT") {
                TRIPREJ.with(|t| t.set(t.get() + 1));
                return;
            }
        }
    }
    let ke = |b: &[Body]| -> f64 {
        let mut ks: Vec<usize> = contacts.iter().flat_map(|c| c.pair).filter(|&k| b[k].inverse_mass > 0.).collect();
        ks.sort_unstable(); ks.dedup();
        ks.iter().map(|&k| {
            let m = 1. / b[k].inverse_mass;
            let iw = b[k].inverse_inertia.try_inverse().unwrap_or_else(rapier3d::na::Matrix3::zeros);
            0.5 * m * b[k].velocity.norm_squared() + 0.5 * b[k].spin.dot(&(iw * b[k].spin))
        }).sum()
    };
    let ke_log = std::env::var_os("LEGOPHYS_BLOCK_QP_KELOG").is_some();
    let ke0 = if ke_log { ke(b) } else { 0. };
    for i in 0..n {
        let d = lam[i] - lam0[i];
        if d != 0. {
            let delta = contacts[i].normal * d;
            all[rows[i]].apply(b, delta);
            all[rows[i]].impulse += delta;
        }
    }
    if ke_log {
        let ke1 = ke(b);
        if ke1 > ke0 * 1.01 + 1e-9 {
            let c = DVLOGN.with(|t| { let c = t.get() + 1; t.set(c); c });
            if c <= 40 { eprintln!("KEUP {c} solve {} n {n} dim {dim} ke {ke0:.4e} -> {ke1:.4e}", STATS.with(|s| s.borrow().solves)); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::{Matrix3, Vector3};
    #[test]
    fn gi_stage2_feasible_never_fails() {
        let mut seed = 99u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1. };
        let mut fails = Vec::new();
        for trial in 0..300 {
            let dim = 6 + 6 * (trial % 3);
            let k = dim / 2 + trial % 40;
            // Rank-deficient G: rows from few distinct normals (duplicated contacts).
            let base = DMatrix::<f64>::from_fn(4 + trial % 8, dim, |_, _| rnd());
            let g = DMatrix::<f64>::from_fn(k, dim, |r, c| base[(r % base.nrows(), c)] * (1. + 0.0 * r as f64));
            let la = DVector::<f64>::from_fn(k, |_, _| { let x = rnd(); if x > 0. { x } else { 0. } });
            let c = g.transpose() * &la;
            let mut a2 = DMatrix::<f64>::zeros(dim + k, k);
            a2.view_mut((0, 0), (dim, k)).copy_from(&g.transpose());
            for r in 0..k { a2[(dim + r, r)] = 1.; }
            let mut h2 = DVector::<f64>::zeros(dim + k);
            h2.rows_mut(0, dim).copy_from(&c);
            let mut it = 0;
            match gi_core(&a2, &h2, dim, 50 * (dim + k), &mut it, 1e-8, &[]) {
                None => fails.push((trial, k, dim, "none")),
                Some((_, v)) => {
                    let e = (g.transpose() * &v - &c).norm() / c.norm().max(1e-300);
                    if e > 1e-8 || v.min() < -1e-9 { fails.push((trial, k, dim, "bad")); }
                    if v.norm() > la.norm() * (1. + 1e-9) { fails.push((trial, k, dim, "notmin")); }
                }
            }
        }
        assert!(fails.is_empty(), "{} fails: {:?}", fails.len(), &fails[..fails.len().min(6)]);
    }
    #[test]
    fn incremental_nnls_matches_dense_warm() {
        let mut seed = 777u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1. };
        let mut bad = Vec::new();
        for trial in 0..200 {
            let (r, m) = (5 + trial % 9, 10 + 3 * (trial % 17));
            let e = DMatrix::<f64>::from_fn(r, m, |_, _| rnd());
            let f = DVector::<f64>::from_fn(r, |_, _| rnd());
            let warm: Vec<usize> = (0..m).filter(|i| (i * 7 + trial) % 3 == 0).take(r).collect();
            let (mut i1, mut i2) = (0, 0);
            let (z1, _) = nnls(&e, &f, 10_000, &mut i1, &warm);
            let (z2, _) = nnls_dense(&e, &f, 10_000, &mut i2, &warm);
            let (r1, r2) = ((&e * &z1 - &f).norm(), (&e * &z2 - &f).norm());
            // KKT: dual feasibility
            let w = e.transpose() * (&f - &e * &z1);
            let kkt = (0..m).all(|j| z1[j] > 0. || w[j] <= 1e-9);
            if (r1 - r2).abs() > 1e-9 * (1. + r2) || !kkt { bad.push((trial, r1, r2, kkt)); }
        }
        assert!(bad.is_empty(), "{:?}", &bad[..bad.len().min(5)]);
    }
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
