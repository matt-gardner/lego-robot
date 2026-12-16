#[cfg(test)]
mod annular_checks;
pub mod arm;
mod cold_static;
mod depen;
mod spin_predict;
pub mod collision;
mod face_clip;
mod face_normal;
#[cfg(test)]
mod contact_checks;
mod narrow_profile;
mod block_qp;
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

/// Diagnostic env switches read once per process (hot-path `env::var_os`
/// takes the environment lock on every call). Same semantics for switches
/// set before the process starts, which is how every caller uses them.
macro_rules! env_flag {
    ($name:literal) => {{
        // Unit tests toggle some switches at runtime (face_clip, tube): read live there.
        #[cfg(test)]
        let v = std::env::var_os($name).is_some();
        #[cfg(not(test))]
        let v = {
            static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *S.get_or_init(|| std::env::var_os($name).is_some())
        };
        v
    }};
}
pub(crate) use env_flag;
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
/// DIAG: cached usize env value for diagnostic probes (None when unset/invalid).
pub(crate) fn env_flag_usize(name: &'static str) -> Option<usize> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, Option<usize>>>> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    *map.lock().unwrap().entry(name).or_insert_with(|| std::env::var(name).ok().and_then(|s| s.parse().ok()))
}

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
/// Exact predicate form of `deepest_contact_with_annuli(..).map_or(0, depth) > thr`:
/// repair and refine act on each manifold independently, so manifolds are
/// processed one at a time (deepest raw first) and the query stops at the
/// first point deeper than `thr`. Same points, same f32->f64 comparison.
pub(crate) fn cold_deeper_than(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    first_annuli: &collision::Annuli,
    second_annuli: &collision::Annuli,
    relative: &rapier3d::na::Isometry3<f64>,
    thr: f64,
) -> bool {
    use rapier3d::parry::query::{
        ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher,
    };
    let rel32 = relative.cast();
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    DefaultQueryDispatcher
        .contact_manifolds(&rel32, first.as_ref(), second.as_ref(), 0., &mut manifolds, &mut None)
        .unwrap();
    let raw = |m: &ContactManifold<(), V>| m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
    let mut order: Vec<usize> = (0..manifolds.len()).collect();
    order.sort_by(|&x, &y| raw(&manifolds[x]).total_cmp(&raw(&manifolds[y])));
    let mut one = Vec::with_capacity(4);
    for i in order {
        one.clear();
        one.push(manifolds[i].clone());
        tube::repair_invalid(first, second, &rel32, &mut one);
        tube::COLD_QUERY.with(|f| f.set(true));
        tube::refine(first, second, first_annuli, second_annuli, &rel32, 0., &mut one);
        tube::COLD_QUERY.with(|f| f.set(false));
        if one.iter().any(|m| m.points.iter().any(|p| -f64::from(p.dist) > thr)) {
            return true;
        }
    }
    false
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
    tube::repair_invalid(first, second, &relative.cast(), &mut manifolds);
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
/// LEGOPHYS_BLOCK_FRIC_CAP (experiment): a block normal solve may not raise
/// the friction radius of its rows; radius = mu * min(load, pre-block load)
/// for the rest of the solve (tests the block/Coulomb pumping hypothesis).
/// LEGOPHYS_BLOCK_SKIP_STALE: restore the old (buggy) behaviour where a block
/// solve does not invalidate the row-skip cache (A/B diagnosis only).
fn block_skip_stale() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_SKIP_STALE").is_some())
}
fn block_fric_cap() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_FRIC_CAP").is_some())
}
fn block_stats() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_BLOCK_STATS").is_some())
}
pub(crate) fn block_stats_pub() -> bool {
    block_stats()
}
fn block_normal_solve(b: &mut [Body], all: &mut [Contact], rows: &[usize], cache: &mut BlockCache) {
    use rapier3d::na::{DMatrix, DVector};
    let n = rows.len();
    if n == 0 {
        return;
    }
    if block_qp::enabled() {
        return block_qp::solve(b, all, rows, block_stats());
    }
    let stats = block_stats();
    let t_all = std::time::Instant::now();
    let (mut t_lu, mut t_cg, mut factorisations) = (0f64, 0f64, 0usize);
    let contacts: Vec<Contact> = rows.iter().map(|&i| all[i].clone()).collect();
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    if n > block_max() {
        // Oversized block: matrix-free CG (memory O(rows), never a dense W).
        block_normal_solve_mf(b, all, rows, &contacts);
        return;
    }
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

/// Matrix-free version of the oversized-block path: the same active-set
/// iteration and Jacobi-PCG on W[S,S] + eps*|diag| with W = J M^-1 J^T applied
/// through per-body impulse accumulators. Memory and per-matvec work are
/// O(rows + bodies) instead of O(rows^2).
fn block_normal_solve_mf(b: &mut [Body], all: &mut [Contact], rows: &[usize], contacts: &[Contact]) {
    let n = rows.len();
    let rel = |b: &[Body], c: &Contact| c.normal.dot(&(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0])));
    // Local body index map.
    let mut bodies: Vec<usize> = contacts.iter().flat_map(|c| c.pair).filter(|&k| b[k].inverse_mass > 0.).collect();
    bodies.sort_unstable();
    bodies.dedup();
    let loc = |k: usize| bodies.binary_search(&k).ok();
    let sides: Vec<[(f64, Option<usize>, V); 2]> = contacts.iter().map(|c| {
        [(-1., loc(c.pair[0]), c.arms[0]), (1., loc(c.pair[1]), c.arms[1])]
    }).collect();
    // W x restricted to the active set (x zero elsewhere), returning all rows.
    let matvec = |x: &[f64], act: &[bool], out: &mut [f64]| {
        let mut lin = vec![V::zeros(); bodies.len()];
        let mut ang = vec![V::zeros(); bodies.len()];
        for i in 0..n {
            if !act[i] || x[i] == 0. { continue; }
            for &(s, l, r) in &sides[i] {
                if let Some(l) = l {
                    let j = contacts[i].normal * (s * x[i]);
                    lin[l] += j;
                    ang[l] += r.cross(&j);
                }
            }
        }
        for i in 0..n {
            let mut v = 0.;
            for &(s, l, r) in &sides[i] {
                if let Some(l) = l {
                    let body = &b[bodies[l]];
                    let dv = lin[l] * body.inverse_mass + (body.inverse_inertia * ang[l]).cross(&r);
                    v += s * contacts[i].normal.dot(&dv);
                }
            }
            out[i] = v;
        }
    };
    let diag: Vec<f64> = (0..n).map(|i| {
        let c = &contacts[i];
        let mut v = 0.;
        for (si, ki, ri) in [(-1., c.pair[0], c.arms[0]), (1., c.pair[1], c.arms[1])] {
            for (sj, kj, rj) in [(-1., c.pair[0], c.arms[0]), (1., c.pair[1], c.arms[1])] {
                if ki != kj || b[ki].inverse_mass == 0. { continue; }
                let body = &b[ki];
                let dv = c.normal * body.inverse_mass + (body.inverse_inertia * rj.cross(&c.normal)).cross(&ri);
                v += si * sj * c.normal.dot(&dv);
            }
        }
        v
    }).collect();
    let eps = block_eps();
    let lam0: Vec<f64> = contacts.iter().map(|c| c.normal.dot(&c.impulse)).collect();
    let u: Vec<f64> = contacts.iter().map(|c| rel(b, c) + c.bias).collect();
    let mut active: Vec<bool> = (0..n).map(|i| lam0[i] > 0. || u[i] < 0.).collect();
    let mut dl = vec![0.; n];
    let dot = |a: &[f64], c: &[f64], act: &[bool]| (0..n).filter(|&i| act[i]).map(|i| a[i] * c[i]).sum::<f64>();
    let mut ap = vec![0.; n];
    for _ in 0..8 {
        let m = active.iter().filter(|&&a| a).count();
        if m == 0 { break; }
        let dg: Vec<f64> = (0..n).map(|i| diag[i] + eps * diag[i].abs().max(1e-12)).collect();
        let r: Vec<f64> = (0..n).map(|i| if active[i] { -u[i] } else { 0. }).collect();
        let mut x = vec![0.; n];
        let mut res = r.clone();
        let mut z: Vec<f64> = (0..n).map(|i| res[i] / dg[i].max(1e-300)).collect();
        let mut p = z.clone();
        let mut rz = dot(&res, &z, &active);
        let r0 = dot(&r, &r, &active).max(1e-300);
        let tol = block_cg_tol() * block_cg_tol() * r0;
        let mut it = 0;
        while dot(&res, &res, &active) > tol && it < 4 * m {
            matvec(&p, &active, &mut ap);
            for i in 0..n { if active[i] { ap[i] += (dg[i] - diag[i]) * p[i]; } }
            let alpha = rz / dot(&p, &ap, &active);
            for i in 0..n {
                if active[i] { x[i] += alpha * p[i]; res[i] -= alpha * ap[i]; }
            }
            for i in 0..n { z[i] = if active[i] { res[i] / dg[i].max(1e-300) } else { 0. }; }
            let rz2 = dot(&res, &z, &active);
            for i in 0..n { p[i] = z[i] + p[i] * (rz2 / rz); }
            rz = rz2;
            it += 1;
        }
        if block_stats() {
            eprintln!("BLOCKCGMF {m} iters {it} rel_res {:.1e}", (dot(&res, &res, &active) / r0).sqrt());
        }
        dl = x;
        let mut changed = false;
        for i in 0..n {
            if active[i] && lam0[i] + dl[i] < 0. { active[i] = false; changed = true; }
        }
        if !changed { break; }
    }
    for i in 0..n {
        let d = (lam0[i] + dl[i]).max(0.) - lam0[i];
        if d != 0. {
            let delta = contacts[i].normal * d;
            all[rows[i]].apply(b, delta);
            all[rows[i]].impulse += delta;
        }
    }
}

/// DIAG LEGOPHYS_PGS_INNER (default 1 = off).
pub(crate) fn pgs_inner() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_PGS_INNER").ok().and_then(|s| s.parse().ok()).filter(|&m: &usize| m >= 1).unwrap_or(1))
}

fn bits_eq(x: &V, y: &V) -> bool {
    x.x.to_bits() == y.x.to_bits() && x.y.to_bits() == y.y.to_bits() && x.z.to_bits() == y.z.to_bits()
}
thread_local! {
    /// LEGOPHYS_NO_ROW_SKIP=1 restores the full sweep (A/B identity checks).
    static SKIP_DISABLED: std::cell::Cell<bool> =
        std::cell::Cell::new(std::env::var("LEGOPHYS_NO_ROW_SKIP").is_ok_and(|v| v == "1"));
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
        // L2: n.K.n with K = 1/m - [r]x I^-1 [r]x cancels catastrophically for
        // huge arms (s14 t194: 1e9 mm arm, kn = -3.8 -> PGS diverged to
        // 1e296 -> NaN "lost brick"). A non-positive or non-finite kn is
        // impossible for a valid row; only then use the cancellation-free
        // sum form 1/ma + 1/mb + (ra x n).Ia^-1(ra x n) + (rb x n).Ib^-1(rb x n).
        let kn = if kn > 0. && kn.is_finite() {
            kn
        } else {
            let (ca, cb) = (r.cross(&n), s.cross(&n));
            b[a].inverse_mass + b[d].inverse_mass + ca.dot(&(b[a].inverse_inertia * ca)) + cb.dot(&(b[d].inverse_inertia * cb))
        };
        // Exact tangent-plane effective mass (Rapier: two 1D friction rows
        // with their own effective masses, jointly clamped to the cone).
        let t1 = if n.x.abs() < 0.9 { n.cross(&V::x()) } else { n.cross(&V::y()) }.normalize();
        let t2 = n.cross(&t1);
        let (k11, k12, k22) = (t1.dot(&(k * t1)), t1.dot(&(k * t2)), t2.dot(&(k * t2)));
        let robust = |t: V, v: f64| if v > 0. && v.is_finite() { v } else {
            let (ca, cb) = (r.cross(&t), s.cross(&t));
            b[a].inverse_mass + b[d].inverse_mass + ca.dot(&(b[a].inverse_inertia * ca)) + cb.dot(&(b[d].inverse_inertia * cb))
        };
        let (k11, k22) = (robust(t1, k11), robust(t2, k22));
        let det = k11 * k22 - k12 * k12;
        // Per-row tangent effective masses k11 = t1.K.t1, k22 = t2.K.t2.
        let inv = [k11, 0., k22];
        let _ = (k12, det);
        factors.push((k, 1. / kn, (t1, t2, inv), k * n));
        if warm_start {
            c.apply(b, c.impulse);
        }
    }
    let mut residual = f64::INFINITY;
    let count = contacts.len();
    let outer = limit;
    let block_rows: Vec<bool> = BLOCK_ROWS.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let block_rows = if block_rows.len() == count { block_rows } else { Vec::new() };
    let heavy_bodies: Vec<bool> = BLOCK_HEAVY.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let mut bcache = BlockCache::new();
    block_qp::begin_solve();
    let mut sweeps_run = 0usize;
    let prof = narrow_profile::enabled();
    let mut worst = (-1f64, [0usize, 0usize]);
    // Exact skip of no-op rows: a row whose last update was exactly zero and
    // whose two bodies are bitwise unchanged since then would compute the
    // same zero update again (the row update is a pure function of its two
    // bodies' velocity/spin and its own impulse), so it is skipped.
    let skip_rows = !SKIP_DISABLED.with(|d| d.get());
    let mut version = vec![0u32; if skip_rows { b.len() } else { 0 }];
    let mut seen: Vec<(bool, u32, u32)> = vec![(false, 0, 0); if skip_rows { contacts.len() } else { 0 }];
    let mut before: Vec<(V, V)> = Vec::new();
    // A body with zero inverse mass/inertia and +0 velocity/spin is an exact
    // fixed point of apply(): +0 + (x * 0) = +0 for every finite x (including
    // -0 products), so its apply is skipped.
    let fixed: Vec<bool> = b.iter().map(|x| {
        x.inverse_mass.to_bits() == 0 && x.inverse_inertia.iter().all(|e| e.to_bits() == 0)
            && x.velocity.iter().chain(x.spin.iter()).all(|e| e.to_bits() == 0)
    }).collect();
    let mut fcap = vec![f64::INFINITY; contacts.len()];
    let mut block_touched = vec![false; contacts.len()];
    for sweep in 0..limit {
        sweeps_run += 1;
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepBegin,||());
        if skip_rows {
            before.clear();
            before.extend(b.iter().map(|x| (x.velocity, x.spin)));
        }
        residual = extra(b);
        if skip_rows {
            for (i, (x, (v0, s0))) in b.iter().zip(&before).enumerate() {
                if !bits_eq(&x.velocity, v0) || !bits_eq(&x.spin, s0) {
                    version[i] = version[i].wrapping_add(1);
                }
            }
        }
        for (ci, (c, (k, m, t, kn_vec))) in contacts.iter_mut().zip(&factors).enumerate() {
            let [a, d] = c.pair;
            if skip_rows {
                let (z, va, vd) = seen[ci];
                if z && version[a] == va && version[d] == vd {
                    if prof {
                        narrow_profile::zero_delta(true);
                    }
                    continue;
                }
            }
            let [r, s] = c.arms;
            let n = c.normal;
            let v = b[d].speed(s) - b[a].speed(r);
            let old = n.dot(&c.impulse);
            let load = (old - (n.dot(&v) + c.bias) * m).max(0.);
            // (k * n) is constant per row: precomputed, bit-identical to k * n * x.
            let slip = v + kn_vec * (load - old);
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
            let radius = if c.bias > 0. && !unified_row() { 0. } else { c.friction * load.min(fcap[ci]) };
            let next = n * load
                + if tangent.norm_squared() > radius * radius {
                    tangent.normalize() * radius
                } else {
                    tangent
                };
            let delta = next - c.impulse;
            let zero = skip_rows && delta == V::zeros() && bits_eq(&next, &c.impulse);
            let pre = if zero { Some([b[a].velocity, b[a].spin, b[d].velocity, b[d].spin]) } else { None };
            // A ±0 update leaves every nonzero velocity/spin component unchanged
            // (x + ±0 = x for x != 0; r x ±0 and I·(±0) are ±0), so apply() is an
            // exact no-op on a body with no zero component: skip it.
            let zero_delta = delta == V::zeros();
            let nz = |x: &Body| x.velocity.iter().chain(x.spin.iter()).all(|e| *e != 0.);
            if !fixed[a] && !(zero_delta && nz(&b[a])) {
                b[a].apply(c.arms[0], -delta);
            }
            if !fixed[d] && !(zero_delta && nz(&b[d])) {
                b[d].apply(c.arms[1], delta);
            }
            c.impulse = next;
            residual = residual.max(delta.norm_squared());
            if skip_rows {
                // A zero update can still flip a signed zero (-0 + 0 = +0): count
                // any bit change as a body change so skipping stays bit-exact.
                let changed_a = pre.map_or(true, |p| !bits_eq(&p[0], &b[a].velocity) || !bits_eq(&p[1], &b[a].spin));
                let changed_d = pre.map_or(true, |p| !bits_eq(&p[2], &b[d].velocity) || !bits_eq(&p[3], &b[d].spin));
                if changed_a {
                    version[a] = version[a].wrapping_add(1);
                }
                if changed_d {
                    version[d] = version[d].wrapping_add(1);
                }
                seen[ci] = (zero && !changed_a && !changed_d, version[a], version[d]);
            }
            if prof && delta.norm_squared() > worst.0 {
                worst = (delta.norm_squared(), c.pair);
            }
            if prof {
                narrow_profile::zero_delta(delta == V::zeros());
            }
        }
        if prof {
            narrow_profile::curve(sweeps_run - 1, residual, worst.1);
            worst = (-1., [0, 0]);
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
            for (body, rows) in islands.iter() {
                if block_stats() {
                    let mut others: Vec<usize> = rows.iter().map(|&i| { let p = contacts[i].pair; if p[0] == *body { p[1] } else { p[0] } }).collect();
                    others.sort_unstable(); others.dedup();
                    eprintln!("BLOCKISLAND {} {} body {} invm {:.3e} neighbours {} count {}", rows.len(), if rows.len() <= block_max() { "direct" } else { "cg" }, body, b[*body].inverse_mass, others.len(), count);
                    if rows.len() > 1000 {
                        let mut per: std::collections::BTreeMap<usize, (usize, std::collections::HashSet<[i64; 6]>)> = Default::default();
                        for &i in rows.iter() {
                            let c = &contacts[i];
                            let o = if c.pair[0] == *body { c.pair[1] } else { c.pair[0] };
                            let arm = if c.pair[0] == *body { c.arms[0] } else { c.arms[1] };
                            let q = |x: f64| (x * 1e4).round() as i64; // 0.1 um / 1e-4
                            let e = per.entry(o).or_default();
                            e.0 += 1;
                            e.1.insert([q(arm.x), q(arm.y), q(arm.z), q(c.normal.x), q(c.normal.y), q(c.normal.z)]);
                        }
                        for (o, (n, u)) in per {
                            eprintln!("BLOCKPAIR body {} other {} invm_other {:.3e} rows {} distinct {}", body, o, b[o].inverse_mass, n, u.len());
                        }
                    }
                }
                {
                    if block_fric_cap() {
                        let pre: Vec<f64> = rows.iter().map(|&i| contacts[i].normal.dot(&contacts[i].impulse)).collect();
                        block_normal_solve(b, contacts, rows, &mut bcache);
                        for (&i, p) in rows.iter().zip(pre) {
                            fcap[i] = fcap[i].min(p.max(0.));
                        }
                    } else {
                        block_normal_solve(b, contacts, rows, &mut bcache);
                    }
                    for &i in rows.iter() {
                        if i < block_touched.len() { block_touched[i] = true; }
                    }
                    // The block changed these bodies' velocities outside the
                    // row loop: invalidate the zero-update skip cache for them
                    // (the per-sweep `before` snapshot is taken after this).
                    if skip_rows && !block_skip_stale() {
                        for &i in rows.iter() {
                            for &body in &contacts[i].pair {
                                version[body] = version[body].wrapping_add(1);
                            }
                        }
                    }
                }
            }
        }
        if residual <= tolerance * tolerance {
            break;
        }
    }
    let returned_update_norm=residual.sqrt();
    // LEGOPHYS_BLOCK_NOWARM (diag): rows a block solve touched in this solve
    // carry no warm start out (impulse already applied to velocities; only the
    // stored value feeding the next tick is cleared). Also logs the stored
    // load's net-vs-sum ratio over touched rows (LEGOPHYS_BLOCK_NULLSPACE).
    if block_touched.iter().any(|&t| t) {
        if std::env::var_os("LEGOPHYS_BLOCK_NULLSPACE").is_some() {
            let mut per: std::collections::BTreeMap<[usize; 2], (V, f64)> = Default::default();
            for (c, &t) in contacts.iter().zip(&block_touched) {
                if t {
                    let e = per.entry(c.pair).or_insert((V::zeros(), 0.));
                    e.0 += c.impulse;
                    e.1 += c.impulse.norm();
                }
            }
            let (mut worst, mut wp, mut ws) = (1f64, [0, 0], 0f64);
            for (p, (net, sum)) in per {
                if sum > 1e-3 && net.norm() / sum < worst { worst = net.norm() / sum; wp = p; ws = sum; }
            }
            eprintln!("BLOCKNULL worst_pair {wp:?} net/sum {worst:.3e} sum {ws:.3e}");
        }
        if std::env::var_os("LEGOPHYS_BLOCK_NOWARM").is_some() {
            for (c, &t) in contacts.iter_mut().zip(&block_touched) {
                if t { c.impulse = V::zeros(); }
            }
        }
    }
    narrow_profile::sweeps(sweeps_run);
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
