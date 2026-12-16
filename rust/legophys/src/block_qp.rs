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
    nnls_s: f64,
    total_s: f64,
}
thread_local! { static STATS: std::cell::RefCell<Stats> = std::cell::RefCell::new(Stats::default()); }

/// Totals line for LEGOPHYS_BLOCK_STATS (printed every 1000 solves and by callers).
fn report(s: &Stats) {
    eprintln!(
        "BLOCKQPSTATS solves {} mean_iters {:.2} max_iters {} capped_applied {} capped_skipped {} infeasible {} nonfinite {} nnls_s {:.3} total_s {:.3}",
        s.solves, s.iters as f64 / s.solves.max(1) as f64, s.max_iters, s.capped_applied, s.capped_skipped, s.infeasible, s.nonfinite, s.nnls_s, s.total_s
    );
}

/// Lawson-Hanson NNLS: min |E z - f|, z >= 0 (E is r x m with small r).
/// Returns (z, hit_cap). Each inner step counts one iteration.
fn nnls(e: &DMatrix<f64>, f: &DVector<f64>, cap: usize, iters: &mut usize, warm: &[usize]) -> (DVector<f64>, bool) {
    let m = e.ncols();
    let mut z = DVector::<f64>::zeros(m);
    let mut passive = vec![false; m];
    let tol = 1e-12 * e.amax().max(1e-300) * (m as f64);
    // Normal equations on the passive set from the precomputed Gram E^T E
    // (|P| <= 6k+1, small); SVD fallback when the Cholesky factor fails.
    let gram = e.transpose() * e;
    let etf = e.transpose() * f;
    let ls = |p: &[usize]| -> Option<DVector<f64>> {
        let gp = DMatrix::<f64>::from_fn(p.len(), p.len(), |r, c| gram[(p[r], p[c])]);
        let rhs = DVector::<f64>::from_fn(p.len(), |r, _| etf[p[r]]);
        if let Some(ch) = gp.cholesky() {
            return Some(ch.solve(&rhs));
        }
        let ep = DMatrix::<f64>::from_fn(e.nrows(), p.len(), |r, c| e[(r, p[c])]);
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
        let w = &etf - &gram * &z;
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

pub(crate) fn solve(b: &mut [Body], all: &mut [Contact], rows: &[usize], stats: bool) {
    let n = rows.len();
    if n == 0 {
        return;
    }
    let t_start = std::time::Instant::now();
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
    let contacts: Vec<Contact> = rows.iter().map(|&i| all[i].clone()).collect();
    let mut jrow = DMatrix::<f64>::zeros(n, dim);
    for (i, c) in contacts.iter().enumerate() {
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
        let Some(ch) = m6.cholesky() else { return };
        kfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(&m6);
        cfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(&ch.l());
    }
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    let lam0 = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| c.normal.dot(&c.impulse)));
    let u = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| rel(b, c) + c.bias));
    let u_free = &u - &jrow * (&kfull * (jrow.transpose() * &lam0));
    let a = &jrow * &cfull;
    let h = -u_free;
    let mut e = DMatrix::<f64>::zeros(dim + 1, n);
    e.view_mut((0, 0), (dim, n)).copy_from(&a.transpose());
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
        let w = &kfull * (jrow.transpose() * &lam);
        let unew = &jrow * &w - &h;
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
