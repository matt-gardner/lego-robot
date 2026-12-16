#[cfg(test)]
mod annular_checks;
pub mod arm;
mod cold_static;
pub mod collision;
mod face_clip;
#[cfg(test)]
mod contact_checks;
mod narrow_profile;
#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod impulse_ledger;
pub mod pile;
mod rolling;
pub mod settlement;
mod static_manifold;
mod support_witness;
pub mod tube;
use rapier3d::na::{Matrix3, Vector3};
type V = Vector3<f64>;
type M = Matrix3<f64>;
#[cfg(all(test, feature="python"))]
use crate::pile::python::target52::stage_accounting as stage;

// A cached separating axis can become degenerate as thin convex faces slide.
// Recompute suspicious contacts from scratch, retaining any genuine overlap.
fn refresh_deep_pair(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    relative: &rapier3d::na::Isometry3<f32>,
    manifolds: &mut Vec<rapier3d::parry::query::ContactManifold<(), V>>,
    workspace: &mut Option<rapier3d::parry::query::ContactManifoldsWorkspace>,
) {
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
    if manifolds
        .iter()
        .any(|m| m.points.iter().any(|p| p.dist < -0.03))
    {
        manifolds.clear();
        *workspace = None;
        DefaultQueryDispatcher
            .contact_manifolds(
                relative,
                first.as_ref(),
                second.as_ref(),
                0.,
                manifolds,
                workspace,
            )
            .unwrap();
    }
}

/// Use the same narrow phase for correction and admission: closest-point
/// queries can disagree with clipped face manifolds on thin compound walls.
fn deepest_contact(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    relative: &rapier3d::na::Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    deepest_contact_with_annuli(
        first,
        second,
        &collision::Annuli::new(),
        &collision::Annuli::new(),
        relative,
    )
}
fn deepest_contact_with_annuli(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    first_annuli: &collision::Annuli,
    second_annuli: &collision::Annuli,
    relative: &rapier3d::na::Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    use rapier3d::parry::query::{
        ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher,
    };
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    DefaultQueryDispatcher
        .contact_manifolds(
            &relative.cast(),
            first.as_ref(),
            second.as_ref(),
            0.,
            &mut manifolds,
            &mut None,
        )
        .unwrap();
    tube::COLD_QUERY.with(|f| f.set(true));
    tube::refine(
        first,
        second,
        first_annuli,
        second_annuli,
        &relative.cast(),
        0.,
        &mut manifolds,
    );
    tube::COLD_QUERY.with(|f| f.set(false));
    let mut result = None;
    let mut deepest = 0.;
    for m in manifolds {
        let local = m.subshape_pos1.unwrap_or_default();
        for point in m.points {
            if point.dist < deepest {
                deepest = point.dist;
                result = Some((
                    -f64::from(deepest),
                    (local.rotation * m.local_n1).cast::<f64>().normalize(),
                    (local * point.local_p1).cast::<f64>(),
                ));
            }
        }
    }
    result
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub struct Body {
    pub velocity: V,
    pub spin: V,
    pub inverse_mass: f64,
    pub inverse_inertia: M,
}

impl Body {
    fn speed(&self, r: V) -> V {
        self.velocity + self.spin.cross(&r)
    }
    fn apply(&mut self, r: V, impulse: V) {
        self.velocity += impulse * self.inverse_mass;
        self.spin += self.inverse_inertia * r.cross(&impulse);
    }
    fn response(&self, r: V) -> M {
        let x = r.cross_matrix();
        M::identity() * self.inverse_mass - x * self.inverse_inertia * x
    }
}

#[derive(Clone)]
pub struct Contact {
    pub pair: [usize; 2],
    pub arms: [V; 2],
    pub normal: V,
    pub friction: f64,
    pub impulse: V,
    /// Speculative closing allowance (gap / dt) for a not-yet-touching
    /// witness; 0 for every touching contact, leaving its equation unchanged.
    pub bias: f64,
}

impl Contact {
    fn apply(&self, b: &mut [Body], delta: V) {
        b[self.pair[0]].apply(self.arms[0], -delta);
        b[self.pair[1]].apply(self.arms[1], delta);
    }
}

/// World-space impulses persist between calls. Normals point from A to B.
/// Returns the last maximum impulse update so callers can detect nonconvergence.
pub fn solve(b: &mut [Body], contacts: &mut [Contact], limit: usize, tolerance: f64) -> f64 {
    solve_with(b, contacts, limit, tolerance, true, |_| 0.)
}

/// DIAG solver variants (defaults = plain forward PGS, bit-identical).
fn pgs_variant() -> (f64, bool) {
    static S: std::sync::OnceLock<(f64, bool)> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let sor = std::env::var("LEGOPHYS_PGS_SOR").ok().and_then(|s| s.parse().ok()).filter(|w: &f64| *w > 0. && *w < 2.).unwrap_or(1.);
        (sor, std::env::var_os("LEGOPHYS_PGS_SYM").is_some())
    })
}

/// LEGOPHYS_UNIFIED_ROW: one row law for every row within prediction
/// (A's arm fix, shared): approach allowance max(dist, 0)/dt for any positive
/// gap (no 5 um cut), friction always capped by the row's own normal load
/// (no speculative friction zeroing), warm impulse kept across the boundary.
pub(crate) fn unified_row() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_UNIFIED_ROW").is_some())
}

std::thread_local! {
    /// DIAG LEGOPHYS_TANGENT_BIAS: per-row tangential drift velocity (Rapier's
    /// tangent rhs bias (p1 - p2).t / dt), set by the pile substep path for the
    /// next solve only; empty = none.
    pub(crate) static TBIAS: std::cell::RefCell<Vec<V>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn squeeze_cfm() -> bool {
    std::env::var_os("LEGOPHYS_CFM_SQUEEZE").is_some()
}

std::thread_local! {
    /// DIAG LEGOPHYS_CFM_SQUEEZE: rows that get CFM (detected squeeze sets),
    /// set by the pile substep path; empty = all rows (plain LEGOPHYS_CFM).
    pub(crate) static CFM_ROWS: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn pgs_cfm_active() -> bool {
    std::env::var_os("LEGOPHYS_CFM").is_some() && std::env::var_os("LEGOPHYS_CFM_NOSTAB").is_none()
}

std::thread_local! {
    /// DIAG: true while running Rapier's hard no-bias stabilisation pass.
    pub(crate) static CFM_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn pgs_cfm() -> f64 {
    if CFM_OFF.with(|c| c.get()) {
        return 1.;
    }
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_CFM").ok().and_then(|s| s.parse().ok()).filter(|f: &f64| *f > 0. && *f <= 1.).unwrap_or(1.))
}

std::thread_local! {
    /// DIAG LEGOPHYS_BLOCK with the pile trigger: rows of heavy-load islands.
    pub(crate) static BLOCK_ROWS: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static BLOCK_HEAVY: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn block_on() -> bool {
    block_max() > 0
}

fn block_cg_tol() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK_CG_TOL").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-8))
}

fn block_tail() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK_TAIL").ok().and_then(|s| s.parse().ok()).unwrap_or(16))
}

fn block_every() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK_EVERY").ok().and_then(|s| s.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(8))
}

fn block_eps() -> f64 {
    // Relative diagonal regularisation of the block Delassus matrix: coplanar
    // face rows make it singular; this picks a near-minimum-norm solution.
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK_EPS").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-3))
}

fn block_max() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
}

/// DIAG LEGOPHYS_BLOCK=max_rows: direct (active-set) solve of the NORMAL
/// subproblem of all rows, interleaved every 8 PGS sweeps; friction impulses
/// are held fixed during it and re-solved by the following PGS sweeps.
/// Delassus W_ij = s_i s_j n_i . (m^-1 n_j + (I^-1 (r_j x n_j)) x r_i) summed
/// over the bodies the two rows share (s = -1 on pair[0], +1 on pair[1]).
/// Per-solve_with cache: W depends only on normals, arms and inverse
/// mass/inertia, all constant within one solve_with call, so W and the LU of
/// any active subsystem are bitwise the same on every invocation.
pub(crate) type BlockCache = std::collections::HashMap<
    Vec<usize>,
    (rapier3d::na::DMatrix<f64>, Vec<(Vec<usize>, rapier3d::na::LU<f64, rapier3d::na::Dyn, rapier3d::na::Dyn>)>),
>;
fn block_stats() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_STATS").is_some())
}
/// 0 = off, 1 = every block (LEGOPHYS_BLOCK_WOODBURY=1), 2 = only blocks over
/// the dense-LU cap, i.e. in place of CG (LEGOPHYS_BLOCK_WOODBURY=cg).
fn block_woodbury_mode() -> u8 {
    static S: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("LEGOPHYS_BLOCK_WOODBURY").ok().as_deref() {
        Some("1") => 1,
        Some("cg") => 2,
        Some("range") => 3,
        Some("qp") => 4,
        _ => 0,
    })
}
/// DIAG LEGOPHYS_BLOCK_WOODBURY=1: the same active-set normal block, solved
/// through its low-rank structure. W = sum_b U_b K_b U_b^T over the distinct
/// dynamic bodies b of the block (u_i = s_i [n_i; r_i x n_i], K_b =
/// diag(m^-1 I3, I^-1)), so (D + U K U^T)^-1 r = D^-1 (r - U y) with
/// (I + K U^T D^-1 U) y = K U^T D^-1 r: a 6k x 6k solve instead of m x m.
/// Algebraically identical system; differs from LU/CG at rounding level.
/// Returns false (caller falls back to LU/CG) when 6k >= m/2.
fn block_woodbury(b: &mut [Body], all: &mut [Contact], rows: &[usize]) -> bool {
    use rapier3d::na::{DMatrix, DVector, Matrix6};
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
    if block_stats() {
        eprintln!("BLOCKWOODBURY n {n} k {kb} {}", if 12 * kb < n { "woodbury" } else { "fallback" });
    }
    if 12 * kb >= n {
        return false;
    }
    let contacts: Vec<Contact> = rows.iter().map(|&i| all[i].clone()).collect();
    // u[i][slot] for slot = body index in `bodies`.
    let mut ucols: Vec<Vec<(usize, [f64; 6])>> = Vec::with_capacity(n);
    for c in &contacts {
        let mut e = Vec::new();
        for (s, k, r) in [(-1., c.pair[0], c.arms[0]), (1., c.pair[1], c.arms[1])] {
            if b[k].inverse_mass == 0. {
                continue;
            }
            let slot = bodies.iter().position(|&x| x == k).unwrap();
            let rn = r.cross(&c.normal);
            e.push((slot, [s * c.normal.x, s * c.normal.y, s * c.normal.z, s * rn.x, s * rn.y, s * rn.z]));
        }
        ucols.push(e);
    }
    let kmat: Vec<Matrix6<f64>> = bodies.iter().map(|&k| {
        let mut m6 = Matrix6::<f64>::zeros();
        for d in 0..3 { m6[(d, d)] = b[k].inverse_mass; }
        m6.fixed_view_mut::<3, 3>(3, 3).copy_from(&b[k].inverse_inertia);
        m6
    }).collect();
    let dot6 = |x: &[f64; 6], m6: &Matrix6<f64>, y: &[f64; 6]| {
        let mut s = 0.;
        for p in 0..6 { for q in 0..6 { s += x[p] * m6[(p, q)] * y[q]; } }
        s
    };
    let wdiag: Vec<f64> = ucols.iter().map(|e| e.iter().map(|(s, u)| dot6(u, &kmat[*s], u)).sum()).collect();
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    let lam0: Vec<f64> = contacts.iter().map(|c| c.normal.dot(&c.impulse)).collect();
    let u: Vec<f64> = contacts.iter().map(|c| rel(b, c) + c.bias).collect();
    let mut active: Vec<bool> = (0..n).map(|i| lam0[i] > 0. || u[i] < 0.).collect();
    let mut dl = vec![0.; n];
    let dim = 6 * kb;
    for _ in 0..8 {
        let idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        if idx.is_empty() {
            break;
        }
        let dinv: Vec<f64> = idx.iter().map(|&i| 1. / (block_eps() * wdiag[i].abs().max(1e-12))).collect();
        // G = U^T D^-1 U, g = U^T D^-1 r with r = -u.
        let mut g = DMatrix::<f64>::zeros(dim, dim);
        let mut gv = DVector::<f64>::zeros(dim);
        for (p, &i) in idx.iter().enumerate() {
            for (sa, ua) in &ucols[i] {
                for a in 0..6 {
                    gv[6 * sa + a] += ua[a] * dinv[p] * -u[i];
                    for (sb, ub) in &ucols[i] {
                        for c in 0..6 {
                            g[(6 * sa + a, 6 * sb + c)] += ua[a] * dinv[p] * ub[c];
                        }
                    }
                }
            }
        }
        // (I + K G) y = K g
        let mut kfull = DMatrix::<f64>::zeros(dim, dim);
        for (s, m6) in kmat.iter().enumerate() {
            kfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(m6);
        }
        let lhs = DMatrix::<f64>::identity(dim, dim) + &kfull * &g;
        let rhs = &kfull * &gv;
        let Some(y) = lhs.lu().solve(&rhs) else { return false };
        dl = vec![0.; n];
        for (p, &i) in idx.iter().enumerate() {
            let mut uy = 0.;
            for (s, ui) in &ucols[i] {
                for a in 0..6 {
                    uy += ui[a] * y[6 * s + a];
                }
            }
            dl[i] = dinv[p] * (-u[i] - uy);
        }
        if block_stats() {
            // Cross-check against the dense active system.
            let m = idx.len();
            let mut a = DMatrix::<f64>::zeros(m, m);
            let mut r = DVector::<f64>::zeros(m);
            for (p, &i) in idx.iter().enumerate() {
                for (q, &j) in idx.iter().enumerate() {
                    let mut v = 0.;
                    for (sa, ua) in &ucols[i] {
                        for (sb, ub) in &ucols[j] {
                            if sa == sb { v += dot6(ua, &kmat[*sa], ub); }
                        }
                    }
                    a[(p, q)] = v;
                }
                a[(p, p)] += block_eps() * wdiag[i].abs().max(1e-12);
                r[p] = -u[i];
            }
            if let Some(x) = a.lu().solve(&r) {
                let (mut num, mut den) = (0f64, 0f64);
                for (p, &i) in idx.iter().enumerate() { num += (x[p] - dl[i]).powi(2); den += x[p] * x[p]; }
                let dlmax = idx.iter().map(|&i| dl[i].abs()).fold(0., f64::max);
                let lmax = lam0.iter().map(|x| x.abs()).fold(0., f64::max);
                eprintln!("BLOCKWBCHECK m {m} k {kb} rel {:.2e} dlmax {dlmax:.3e} lam0max {lmax:.3e}", (num / den.max(1e-300)).sqrt());
            }
        }
        let mut changed = false;
        for &i in &idx {
            if lam0[i] + dl[i] < 0. {
                active[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..n {
        let d = (lam0[i] + dl[i]).max(0.) - lam0[i];
        if d != 0. {
            let delta = contacts[i].normal * d;
            all[rows[i]].apply(b, delta);
            all[rows[i]].impulse += delta;
        }
    }
    true
}
/// DIAG LEGOPHYS_BLOCK_WOODBURY=range: epsilon-free minimum-norm least-squares
/// block correction dl = W_SS^+ (-u_S) in the 6k range space of W = U K U^T:
/// W^+ = U G^+ K^-1 G^+ U^T with G = U^T U (6k x 6k, pseudo-inverse with a
/// relative singular-value cutoff). Plus an always-on guard: the correction is
/// applied only if it does not increase the block's complementarity residual
/// max_i |min(lambda_i, u_i + bias_i)|.
fn block_range(b: &mut [Body], all: &mut [Contact], rows: &[usize]) {
    use rapier3d::na::{DMatrix, DVector, Matrix6};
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
    let contacts: Vec<Contact> = rows.iter().map(|&i| all[i].clone()).collect();
    let mut ucols: Vec<Vec<(usize, [f64; 6])>> = Vec::with_capacity(n);
    for c in &contacts {
        let mut e = Vec::new();
        for (s, k, r) in [(-1., c.pair[0], c.arms[0]), (1., c.pair[1], c.arms[1])] {
            if b[k].inverse_mass == 0. {
                continue;
            }
            let slot = bodies.iter().position(|&x| x == k).unwrap();
            let rn = r.cross(&c.normal);
            e.push((slot, [s * c.normal.x, s * c.normal.y, s * c.normal.z, s * rn.x, s * rn.y, s * rn.z]));
        }
        ucols.push(e);
    }
    let kmat: Vec<Matrix6<f64>> = bodies.iter().map(|&k| {
        let mut m6 = Matrix6::<f64>::zeros();
        for d in 0..3 { m6[(d, d)] = b[k].inverse_mass; }
        m6.fixed_view_mut::<3, 3>(3, 3).copy_from(&b[k].inverse_inertia);
        m6
    }).collect();
    let Some(kinv): Option<Vec<Matrix6<f64>>> = kmat.iter().map(|m| m.try_inverse()).collect() else { return };
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    let lam0: Vec<f64> = contacts.iter().map(|c| c.normal.dot(&c.impulse)).collect();
    let u: Vec<f64> = contacts.iter().map(|c| rel(b, c) + c.bias).collect();
    let mut active: Vec<bool> = (0..n).map(|i| lam0[i] > 0. || u[i] < 0.).collect();
    let mut dl = vec![0.; n];
    for _ in 0..8 {
        let idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        if idx.is_empty() {
            break;
        }
        let mut g = DMatrix::<f64>::zeros(dim, dim);
        let mut gv = DVector::<f64>::zeros(dim);
        for &i in &idx {
            for (sa, ua) in &ucols[i] {
                for a in 0..6 {
                    gv[6 * sa + a] += ua[a] * -u[i];
                    for (sb, ub) in &ucols[i] {
                        for c in 0..6 {
                            g[(6 * sa + a, 6 * sb + c)] += ua[a] * ub[c];
                        }
                    }
                }
            }
        }
        let smax = g.amax().max(1e-300);
        let Ok(gp) = g.pseudo_inverse(1e-12 * smax) else { return };
        let a1 = &gp * &gv;
        let mut b1 = DVector::<f64>::zeros(dim);
        for (s, ki) in kinv.iter().enumerate() {
            let seg = ki * a1.fixed_rows::<6>(6 * s);
            b1.fixed_rows_mut::<6>(6 * s).copy_from(&seg);
        }
        let c1 = &gp * &b1;
        dl = vec![0.; n];
        for &i in &idx {
            let mut v = 0.;
            for (s, ui) in &ucols[i] {
                for a in 0..6 {
                    v += ui[a] * c1[6 * s + a];
                }
            }
            dl[i] = v;
        }
        let mut changed = false;
        for &i in &idx {
            if lam0[i] + dl[i] < 0. {
                active[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Guard: complementarity residual before/after (u' = u + W d via body velocity change K U^T d).
    if block_stats() {
        let idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        let m = idx.len();
        if m > 0 {
            let mut a = DMatrix::<f64>::zeros(m, m);
            let mut r = DVector::<f64>::zeros(m);
            for (p, &i) in idx.iter().enumerate() {
                for (q, &j) in idx.iter().enumerate() {
                    let mut v = 0.;
                    for (sa, ua) in &ucols[i] {
                        for (sb, ub) in &ucols[j] {
                            if sa == sb {
                                for x in 0..6 { for y in 0..6 { v += ua[x] * kmat[*sa][(x, y)] * ub[y]; } }
                            }
                        }
                    }
                    a[(p, q)] = v;
                }
                r[p] = -u[i];
            }
            for p in 0..m { let d0 = a[(p, p)]; a[(p, p)] += block_eps() * d0.abs().max(1e-12); }
            if let Some(x) = a.lu().solve(&r) {
                let (mut dmax, mut xmax) = (0f64, 0f64);
                for (p, &i) in idx.iter().enumerate() { dmax = dmax.max((x[p] - dl[i]).abs()); xmax = xmax.max(x[p].abs()); }
                eprintln!("BLOCKRANGECMP m {m} k {kb} maxdiff {dmax:.3e} max_epslu {xmax:.3e}");
            }
        }
    }
    if std::env::var_os("LEGOPHYS_BLOCK_RANGE_NOGUARD").is_some() {
        for i in 0..n {
            let d = (lam0[i] + dl[i]).max(0.) - lam0[i];
            if d != 0. {
                let delta = contacts[i].normal * d;
                all[rows[i]].apply(b, delta);
                all[rows[i]].impulse += delta;
            }
        }
        return;
    }
    let d: Vec<f64> = (0..n).map(|i| (lam0[i] + dl[i]).max(0.) - lam0[i]).collect();
    let mut dv = vec![[0f64; 6]; kb];
    for i in 0..n {
        for (s, ui) in &ucols[i] {
            for a in 0..6 { dv[*s][a] += ui[a] * d[i]; }
        }
    }
    let dvk: Vec<[f64; 6]> = (0..kb).map(|s| {
        let mut o = [0.; 6];
        for p in 0..6 { for q in 0..6 { o[p] += kmat[s][(p, q)] * dv[s][q]; } }
        o
    }).collect();
    let (mut before, mut after) = (0f64, 0f64);
    for i in 0..n {
        before = before.max(lam0[i].min(u[i]).abs());
        let mut du = 0.;
        for (s, ui) in &ucols[i] {
            for a in 0..6 { du += ui[a] * dvk[*s][a]; }
        }
        after = after.max((lam0[i] + d[i]).min(u[i] + du).abs());
    }
    let accept_local = after.is_finite() && after <= before;
    // Whole-island guard: every row touching a block body sees the velocity
    // change; rows elsewhere are unchanged, so compare against the max over
    // all rows of this solve.
    let (mut ibefore, mut iafter) = (0f64, 0f64);
    if accept_local {
        let mut lam_new: std::collections::HashMap<usize, f64> = Default::default();
        for i in 0..n { lam_new.insert(rows[i], lam0[i] + d[i]); }
        for (ci, c) in all.iter().enumerate() {
            let lam = c.normal.dot(&c.impulse);
            let uu = rel(b, c) + c.bias;
            ibefore = ibefore.max(lam.min(uu).abs());
            let mut du = 0.;
            let mut touched = false;
            for (s, k, r) in [(-1., c.pair[0], c.arms[0]), (1., c.pair[1], c.arms[1])] {
                if let Some(slot) = bodies.iter().position(|&x| x == k) {
                    touched = true;
                    let o = &dvk[slot];
                    let dvel = V::new(o[0], o[1], o[2]) + V::new(o[3], o[4], o[5]).cross(&r);
                    du += s * c.normal.dot(&dvel);
                }
            }
            let l2 = lam_new.get(&ci).copied().unwrap_or(lam);
            iafter = iafter.max(if touched { l2.min(uu + du).abs() } else { lam.min(uu).abs() });
        }
    }
    let accept = accept_local && iafter.is_finite() && iafter <= ibefore;
    if block_stats() {
        eprintln!("BLOCKRANGE n {n} k {kb} before {before:.3e} after {after:.3e} island {ibefore:.3e} {iafter:.3e} {}",
                  if accept { "accept" } else if accept_local { "skip_island" } else { "skip" });
    }
    if !accept {
        return;
    }
    for i in 0..n {
        if d[i] != 0. {
            let delta = contacts[i].normal * d[i];
            all[rows[i]].apply(b, delta);
            all[rows[i]].impulse += delta;
        }
    }
}
/// Lawson-Hanson NNLS: min |E z - f|, z >= 0. E is r x m (r small).
fn nnls(e: &rapier3d::na::DMatrix<f64>, f: &rapier3d::na::DVector<f64>, iters: &mut usize) -> rapier3d::na::DVector<f64> {
    use rapier3d::na::{DMatrix, DVector};
    let m = e.ncols();
    let mut z = DVector::<f64>::zeros(m);
    let mut passive = vec![false; m];
    let tol = 1e-12 * e.amax().max(1e-300) * (m as f64);
    let ls = |p: &[usize]| -> Option<DVector<f64>> {
        let ep = DMatrix::<f64>::from_fn(e.nrows(), p.len(), |r, c| e[(r, p[c])]);
        ep.svd(true, true).solve(f, 1e-14).ok()
    };
    for _outer in 0..3 * m + 10 {
        let w = e.transpose() * (f - e * &z);
        let mut best = None;
        for j in 0..m {
            if !passive[j] && w[j] > tol && best.is_none_or(|(_, v)| w[j] > v) {
                best = Some((j, w[j]));
            }
        }
        let Some((j, _)) = best else { break };
        passive[j] = true;
        loop {
            *iters += 1;
            let p: Vec<usize> = (0..m).filter(|&i| passive[i]).collect();
            let Some(s) = ls(&p) else { return z };
            if p.iter().enumerate().all(|(c, _)| s[c] > 0.) {
                for (c, &i) in p.iter().enumerate() { z[i] = s[c]; }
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
            if *iters > 20 * m + 100 { return z; }
        }
    }
    z
}
/// DIAG LEGOPHYS_BLOCK_WOODBURY=qp: the block LCP as its velocity-space QP
/// min 1/2 w^T M w s.t. J w + u_free >= 0 over the 6k DOF of the block's
/// dynamic bodies (u_free = u - J K J^T lambda_old: velocity error without the
/// block rows' own impulses). Solved as a least-distance program via NNLS
/// (Lawson-Hanson), with y = C^-1 w, K = C C^T; the NNLS solution gives basic
/// multipliers lambda >= 0 (no nullspace load), applied as lambda - lambda_old.
fn block_qp(b: &mut [Body], all: &mut [Contact], rows: &[usize]) {
    use rapier3d::na::{DMatrix, DVector, Matrix6};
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
        for d in 0..3 { m6[(d, d)] = b[k].inverse_mass; }
        m6.fixed_view_mut::<3, 3>(3, 3).copy_from(&b[k].inverse_inertia);
        let Some(ch) = m6.cholesky() else { return };
        kfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(&m6);
        cfull.view_mut((6 * s, 6 * s), (6, 6)).copy_from(&ch.l());
    }
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    let lam0 = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| c.normal.dot(&c.impulse)));
    let u = DVector::<f64>::from_iterator(n, contacts.iter().map(|c| rel(b, c) + c.bias));
    // u_free = u - J K J^T lambda_old
    let u_free = &u - &jrow * (&kfull * (jrow.transpose() * &lam0));
    // LDP: min |y|^2/2 s.t. A y >= h, A = J C, h = -u_free.
    let a = &jrow * &cfull;
    let h = -u_free;
    let mut e = DMatrix::<f64>::zeros(dim + 1, n);
    e.view_mut((0, 0), (dim, n)).copy_from(&a.transpose());
    for i in 0..n { e[(dim, i)] = h[i]; }
    let mut f = DVector::<f64>::zeros(dim + 1);
    f[dim] = 1.;
    let mut iters = 0;
    let z = nnls(&e, &f, &mut iters);
    let denom = 1. - h.dot(&z);
    if !(denom.is_finite() && denom > 1e-12) {
        if block_stats() { eprintln!("BLOCKQP n {n} k {kb} iters {iters} infeasible"); }
        return;
    }
    let lam = &z / denom;
    if !lam.iter().all(|x| x.is_finite()) {
        return;
    }
    if block_stats() {
        let w = &kfull * (jrow.transpose() * &lam);
        let unew = &jrow * &w - &h; // J w + u_free
        let viol = unew.iter().fold(0f64, |m, x| m.max((-x).max(0.)));
        let comp = lam.iter().zip(unew.iter()).fold(0f64, |m, (l, x)| m.max((l * x).abs()));
        let nz = lam.iter().filter(|x| **x > 0.).count();
        eprintln!("BLOCKQP n {n} k {kb} iters {iters} nonzero {nz} viol {viol:.2e} comp {comp:.2e} lam_max {:.3e} lam0_max {:.3e}",
                  lam.amax(), lam0.amax());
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
fn block_normal_solve(b: &mut [Body], all: &mut [Contact], rows: &[usize], cache: &mut BlockCache) {
    use rapier3d::na::{DMatrix, DVector};
    let n = rows.len();
    if n == 0 {
        return;
    }
    if block_woodbury_mode() == 4 {
        return block_qp(b, all, rows);
    }
    if block_woodbury_mode() == 3 {
        return block_range(b, all, rows);
    }
    let wb = block_woodbury_mode();
    if (wb == 1 || (wb == 2 && n > block_max())) && block_woodbury(b, all, rows) {
        return;
    }
    let stats = block_stats();
    let t_all = std::time::Instant::now();
    let (mut t_lu, mut t_cg, mut factorisations) = (0f64, 0f64, 0usize);
    let contacts: Vec<Contact> = rows.iter().map(|&i| all[i].clone()).collect();
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    let entry = cache.entry(rows.to_vec()).or_insert_with(|| {
    let mut w = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (ci, cj) = (&contacts[i], &contacts[j]);
            let mut v = 0.;
            for (si, ki, ri) in [(-1., ci.pair[0], ci.arms[0]), (1., ci.pair[1], ci.arms[1])] {
                for (sj, kj, rj) in [(-1., cj.pair[0], cj.arms[0]), (1., cj.pair[1], cj.arms[1])] {
                    if ki != kj || b[ki].inverse_mass == 0. {
                        continue;
                    }
                    let body = &b[ki];
                    let dv = cj.normal * body.inverse_mass + (body.inverse_inertia * rj.cross(&cj.normal)).cross(&ri);
                    v += si * sj * ci.normal.dot(&dv);
                }
            }
            w[(i, j)] = v;
        }
    }
    (w, Vec::new())
    });
    let (w, lus) = (&entry.0, &mut entry.1);
    let t_w = t_all.elapsed().as_secs_f64();
    let nnz = w.iter().filter(|x| **x != 0.).count();
    let lam0: Vec<f64> = contacts.iter().map(|c| c.normal.dot(&c.impulse)).collect();
    // Target: u_i + bias_i >= 0 with lambda_i >= 0, complementary.
    let u: Vec<f64> = contacts.iter().map(|c| rel(b, c) + c.bias).collect();
    let mut active: Vec<bool> = (0..n).map(|i| lam0[i] > 0. || u[i] < 0.).collect();
    let mut dl = vec![0.; n];
    for _ in 0..8 {
        let idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        if idx.is_empty() {
            break;
        }
        let m = idx.len();
        let mut a = DMatrix::<f64>::zeros(m, m);
        let mut r = DVector::<f64>::zeros(m);
        for (p, &i) in idx.iter().enumerate() {
            for (q, &j) in idx.iter().enumerate() {
                a[(p, q)] = w[(i, j)];
            }
            a[(p, p)] += block_eps() * w[(i, i)].abs().max(1e-12);
            r[p] = -u[i];
        }
        let x = if m <= block_max() {
            let t0 = std::time::Instant::now();
            let pos = lus.iter().position(|(k, _)| *k == idx);
            let pos = match pos {
                Some(p) => p,
                None => {
                    lus.push((idx.clone(), a.clone().lu()));
                    factorisations += 1;
                    lus.len() - 1
                }
            };
            let Some(x) = lus[pos].1.solve(&r) else { return };
            t_lu += t0.elapsed().as_secs_f64();
            x
        } else {
            let t0 = std::time::Instant::now();
            // Oversized block: Jacobi-preconditioned conjugate gradient on the
            // (symmetric, PSD + eps diag) active-set system.
            let dinv: Vec<f64> = (0..m).map(|p| 1. / a[(p, p)].max(1e-300)).collect();
            let mut x = DVector::<f64>::zeros(m);
            let mut res = r.clone();
            let mut z = DVector::<f64>::from_iterator(m, (0..m).map(|p| res[p] * dinv[p]));
            let mut p = z.clone();
            let mut rz = res.dot(&z);
            let r0 = r.dot(&r).max(1e-300);
            let tol = block_cg_tol() * block_cg_tol() * r0;
            let mut it = 0;
            while res.dot(&res) > tol && it < 4 * m {
                let ap = &a * &p;
                let alpha = rz / p.dot(&ap);
                x += &p * alpha;
                res -= &ap * alpha;
                z = DVector::<f64>::from_iterator(m, (0..m).map(|q| res[q] * dinv[q]));
                let rz2 = res.dot(&z);
                p = &z + &p * (rz2 / rz);
                rz = rz2;
                it += 1;
            }
            let rr = res.dot(&res);
            if block_stats() {
                eprintln!("BLOCKCG {m} iters {it} rel_res {:.1e}", (rr / r.dot(&r).max(1e-300)).sqrt());
            }
            t_cg += t0.elapsed().as_secs_f64();
            x
        };
        dl = vec![0.; n];
        for (p, &i) in idx.iter().enumerate() {
            dl[i] = x[p];
        }
        // Drop rows whose total normal impulse would go negative.
        let mut changed = false;
        for &i in &idx {
            if lam0[i] + dl[i] < 0. {
                active[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..n {
        let d = (lam0[i] + dl[i]).max(0.) - lam0[i];
        if d != 0. {
            let delta = contacts[i].normal * d;
            all[rows[i]].apply(b, delta);
            all[rows[i]].impulse += delta;
        }
    }
    if stats {
        eprintln!("BLOCKTIME n {n} nnz {nnz} w_s {t_w:.3e} lu_s {t_lu:.3e} cg_s {t_cg:.3e} factors {factorisations} total_s {:.3e}",
                  t_all.elapsed().as_secs_f64());
    }
}

/// DIAG LEGOPHYS_PGS_INNER (default 1 = off).
pub(crate) fn pgs_inner() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_PGS_INNER").ok().and_then(|s| s.parse().ok()).filter(|&m: &usize| m >= 1).unwrap_or(1))
}

fn solve_with(
    b: &mut [Body],
    contacts: &mut [Contact],
    limit: usize,
    tolerance: f64,
    warm_start: bool,
    mut extra: impl FnMut(&mut [Body]) -> f64,
) -> f64 {
    #[cfg(all(test, feature="python"))]
    stage::record(stage::Event::SolveBegin{limit,tolerance,warm_start,contacts:contacts.len()},||(&*b,stage::ContactView(contacts)));
    let mut factors = Vec::with_capacity(contacts.len());
    for c in contacts.iter() {
        let [a, d] = c.pair;
        let [r, s] = c.arms;
        let k = b[a].response(r) + b[d].response(s);
        let n = c.normal;
        let kn = n.dot(&(k * n));
        // Exact tangent-plane effective mass (Rapier: two 1D friction rows
        // with their own effective masses, jointly clamped to the cone).
        let t1 = if n.x.abs() < 0.9 { n.cross(&V::x()) } else { n.cross(&V::y()) }.normalize();
        let t2 = n.cross(&t1);
        let (k11, k12, k22) = (t1.dot(&(k * t1)), t1.dot(&(k * t2)), t2.dot(&(k * t2)));
        let det = k11 * k22 - k12 * k12;
        // Per-row tangent effective masses k11 = t1.K.t1, k22 = t2.K.t2.
        let inv = [k11, 0., k22];
        let _ = (k12, det);
        factors.push((k, 1. / kn, (t1, t2, inv)));
        if warm_start {
            c.apply(b, c.impulse);
        }
    }
    let mut residual = f64::INFINITY;
    let (sor, sym) = pgs_variant();
    let cfm = pgs_cfm();
    let count = contacts.len();
    let inner = pgs_inner();
    // DIAG LEGOPHYS_PGS_INNER=m: each outer sweep visits every pair block
    // (consecutive rows of one body pair) m times in a row; outer sweeps are
    // ceil(limit / m), so the row-update budget is unchanged.
    let schedule: Vec<usize> = if inner > 1 {
        let mut s = Vec::with_capacity(count * inner);
        let mut i = 0;
        while i < count {
            let mut j = i + 1;
            while j < count && contacts[j].pair == contacts[i].pair {
                j += 1;
            }
            for _ in 0..inner {
                s.extend(i..j);
            }
            i = j;
        }
        s
    } else {
        (0..count).collect()
    };
    let outer = if inner > 1 { limit.div_ceil(inner) } else { limit };
    let tbias: Vec<V> = TBIAS.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let tbias = if tbias.len() == count { tbias } else { Vec::new() };
    let cfm_rows: Vec<bool> = CFM_ROWS.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let block_rows: Vec<bool> = BLOCK_ROWS.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let block_rows = if block_rows.len() == count { block_rows } else { Vec::new() };
    let heavy_bodies: Vec<bool> = BLOCK_HEAVY.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let cfm_rows = if cfm_rows.len() == count { cfm_rows } else { Vec::new() };
    // Squeeze-only CFM: with LEGOPHYS_CFM_SQUEEZE but no flagged rows, no CFM.
    let cfm = if squeeze_cfm() && !cfm_rows.iter().any(|&f| f) { 1. } else { cfm };
    let mut bcache = BlockCache::new();
    for sweep in 0..outer {
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepBegin,||());
        residual = extra(b);
        let total = schedule.len();
        for idx in 0..total {
            // DIAG LEGOPHYS_PGS_SYM: alternate forward/backward sweeps
            // (symmetric Gauss-Seidel). Default: forward only.
            let i = if sym && sweep % 2 == 1 { schedule[total - 1 - idx] } else { schedule[idx] };
            let c = &mut contacts[i];
            let (k, m, t) = &factors[i];
            let [a, d] = c.pair;
            let [r, s] = c.arms;
            let n = c.normal;
            let v = b[d].speed(s) - b[a].speed(r);
            let old = n.dot(&c.impulse);
            let raw = old - (n.dot(&v) + c.bias) * m;
            // DIAG LEGOPHYS_PGS_SOR=w: over-relaxed normal update (w = 1 is
            // plain PGS, bit-identical).
            let load = if sor == 1. { raw.max(0.) } else { (old + sor * (raw - old)).max(0.) };
            // DIAG LEGOPHYS_CFM=f: Rapier soft-contact regularisation of the
            // normal row, new = f * (old - m dvel) (f = 1 / (1 + cfm_coeff)).
            let load = if cfm < 1. && (cfm_rows.is_empty() || cfm_rows[i]) { (cfm * raw).max(0.) } else { load };
            let slip = v + k * n * (load - old);
            // Rapier tangent rhs: target tangential velocity cancels the
            // witness points' tangential drift this step.
            let slip = if tbias.is_empty() { slip } else { slip + tbias[i] };
            let (t1, t2, inv) = t;
            // Rapier-style: two 1D tangent rows solved sequentially with their
            // own effective masses (velocity refreshed between them), then the
            // pair clamped jointly to the friction disc.
            let s1 = t1.dot(&slip);
            let d1 = if inv[0] > 0. { -s1 / inv[0] } else { 0. };
            let slip2 = slip + k * (*t1 * d1);
            let s2 = t2.dot(&slip2);
            let d2 = if inv[2] > 0. { -s2 / inv[2] } else { 0. };
            let tangent = (c.impulse - n * old) + *t1 * d1 + *t2 * d2;
            let radius = if c.bias > 0. && !unified_row() { 0. } else { c.friction * load };
            let next = n * load
                + if tangent.norm_squared() > radius * radius {
                    tangent.normalize() * radius
                } else {
                    tangent
                };
            let delta = next - c.impulse;
            c.apply(b, delta);
            c.impulse = next;
            residual = residual.max(delta.norm_squared());
        }
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepEnd{max_update_squared:residual},||());
        if block_max() > 0 && sweep % block_every() == block_every() - 1 && !block_rows.is_empty()
            // The block is a normal-load CORRECTION: never in the last
            // LEGOPHYS_BLOCK_TAIL sweeps (default 16), so the final impulses
            // are PGS's own joint normal+friction distribution over
            // redundant rows, warm-started by the block's corrected totals.
            && sweep + block_tail() < outer
        {
            // Per-body blocks (block Gauss-Seidel over heavy bodies): for each
            // body touched by flagged rows, its own rows form one block
            // (neighbours' velocities as they stand). Blocks are small and
            // bounded by one body's contact count, so no island chaining.
            let flagged: Vec<usize> = (0..count).filter(|&i| block_rows[i]).collect();
            let mut per_body: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
            for &i in &flagged {
                for &body in &contacts[i].pair {
                    if b[body].inverse_mass > 0. && heavy_bodies.get(body).copied().unwrap_or(false) {
                        per_body.entry(body).or_default().push(i);
                    }
                }
            }
            let islands = per_body;
            for rows in islands.values() {
                if block_stats() {
                    eprintln!("BLOCKISLAND {} {}", rows.len(), if rows.len() <= block_max() { "direct" } else { "cg" });
                }
                {
                    block_normal_solve(b, contacts, rows, &mut bcache);
                }
            }
        }
        if residual <= tolerance * tolerance {
            break;
        }
    }
    let returned_update_norm=residual.sqrt();
    #[cfg(all(test, feature="python"))]
    stage::record(stage::Event::SolveEnd{returned_update_norm},||(&*b,stage::ContactView(contacts)));
    returned_update_norm
}

#[test]
fn exact_tangent_step_stops_sticking_slip_in_one_sweep() {
    // A sticking contact (well inside the cone) must have its tangential
    // velocity removed by one exact 2D step; the old isotropic bound
    // 1/(trace-kn) took half the step (slip halves per sweep).
    let mut b = [
        Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
        Body { velocity: V::new(0.3, -0.2, -1.), spin: V::zeros(), inverse_mass: 1., inverse_inertia: M::zeros() },
    ];
    let mut c = [Contact { pair: [0, 1], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0. }];
    solve(&mut b, &mut c, 1, 0.);
    assert!(b[1].velocity.xy().norm() < 1e-12, "{:?}", b[1].velocity);
}

#[test]
fn speculative_bias_only_stops_overshoot() {
    // F2: a contact 1 mm ahead with dt 2 ms allows closing at 500 mm/s.
    for (incoming, expected) in [(-300., -300.), (-1500., -500.), (200., 200.)] {
        let mut b = [
            Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
            Body { velocity: V::new(40., 0., incoming), spin: V::zeros(), inverse_mass: 1., inverse_inertia: M::identity() },
        ];
        let mut c = [Contact {
            pair: [0, 1],
            arms: [V::zeros(); 2],
            normal: V::z(),
            friction: 0.5,
            impulse: V::zeros(),
            bias: 1. / 0.002,
        }];
        solve(&mut b, &mut c, 64, 1e-12);
        assert!((b[1].velocity.z - expected).abs() < 1e-9, "{incoming}: {}", b[1].velocity);
        // No pull (non-negative load) and no friction before actual contact.
        assert!(c[0].impulse.z >= 0.);
        assert!(c[0].impulse.xy().norm() == 0.);
    }
}

#[test]
fn stick_slide_release() {
    let mut b = [
        Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass: 0.,
            inverse_inertia: M::zeros(),
        },
        Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass: 1.,
            inverse_inertia: M::identity(),
        },
    ];
    let mut c = [Contact {
        pair: [0, 1],
        arms: [V::zeros(); 2],
        normal: V::z(),
        friction: 0.5,
        impulse: V::zeros(),
        bias: 0.,
    }];
    for (incoming, expected) in [
        (V::new(0.2, 0., -1.), V::zeros()),
        (V::new(3., 4., -2.), V::new(2.4, 3.2, 0.)),
        (V::z(), V::z()),
    ] {
        b[1].velocity = incoming;
        assert!(solve(&mut b, &mut c, 64, 1e-12) < 1e-11);
        assert!((b[1].velocity - expected).norm() < 1e-10);
    }
}
