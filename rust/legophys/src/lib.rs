#[cfg(test)]
mod annular_checks;
pub mod arm;
mod cold_static;
mod depen;
mod spin_predict;
pub mod collision;
mod face_clip;
mod flat_patch;
mod face_normal;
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
mod cap_contact;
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
    solve_with(b, contacts, limit, tolerance, true, |_, _| 0.)
}

/// 0.6.14 zero-impulse fast path; LEGOPHYS_NO_ZERO_PLUS=1 restores the full row update.
fn zero_plus() -> bool {
    !crate::env_flag!("LEGOPHYS_NO_ZERO_PLUS")
}
/// Shared NNCG momentum core (Silcowski 2012), called once after each full projected sweep.
/// `impulses`: current per-row impulses (after the sweep); `lam0`: impulses before the sweep (updated here);
/// `p`: search direction; `rprev`: previous |r|^2; `iter`: momentum calls so far (0 = first).
/// r = impulses - lam0; beta = |r|^2 / rprev, restart (beta = 0) when beta > 1 or non-finite or iter == 0.
/// For each row with beta > 0 and p != 0: q = project(row, impulses + beta p); if q differs, the caller's
/// apply(row, q - impulse) applies (all or part of) that change to its bodies and returns the change actually applied;
/// impulses[row] += returned. Then p = beta p + r, lam0 = impulses.
/// Guarantees hold for convex QPs (CCP); on the Coulomb disc problem it is a heuristic.
pub(crate) fn nncg_momentum(
    impulses: &mut [V],
    lam0: &mut [V],
    p: &mut [V],
    rprev: &mut f64,
    iter: usize,
    project: impl Fn(usize, V) -> V,
    mut apply: impl FnMut(usize, V) -> V,
) {
    let rsq: f64 = impulses.iter().zip(lam0.iter()).map(|(x, l)| (x - l).norm_squared()).sum();
    let beta = if iter == 0 || *rprev <= 0. { 0. } else { rsq / *rprev };
    let beta = if beta > 1. || !beta.is_finite() { 0. } else { beta };
    for ci in 0..impulses.len() {
        let r = impulses[ci] - lam0[ci];
        if beta > 0. && p[ci] != V::zeros() {
            let raw = impulses[ci] + p[ci] * beta;
            let q = project(ci, raw);
            if clamp_restart() && q != raw {
                // Row-level restart: the momentum step would leave this row's admissible set (an active unilateral or
                // friction bound), so it is not applied and the row's direction restarts from its plain PGS step.
                p[ci] = r;
                lam0[ci] = impulses[ci];
                continue;
            }
            let d = q - impulses[ci];
            if d != V::zeros() {
                let applied = apply(ci, d);
                impulses[ci] += applied;
            }
        }
        p[ci] = p[ci] * beta + r;
        lam0[ci] = impulses[ci];
    }
    *rprev = rsq;
}

#[derive(Clone, Copy)]
enum Conv {
    Pgs,
    Sor(f64),
    Nncg,
}
/// Convergence study (default PGS, bitwise unchanged): LEGOPHYS_CONV=sor:<omega> | nncg.
fn conv_mode() -> Conv {
    static S: std::sync::OnceLock<Conv> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("LEGOPHYS_CONV").ok().as_deref() {
        Some("nncg") => Conv::Nncg,
        Some(s) if s.starts_with("sor:") => Conv::Sor(s[4..].parse().expect("LEGOPHYS_CONV=sor:<omega>")),
        _ => Conv::Pgs,
    })
}
fn island_stop() -> Option<f64> {
    static S: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_ISLAND_STOP").ok().and_then(|s| s.parse().ok()).filter(|&v: &f64| v > 0.))
}
fn island_hardcap() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_ISLAND_HARDCAP").ok().and_then(|s| s.parse().ok()).filter(|&v| v >= 1).unwrap_or(16))
}
thread_local! {
    /// [solves, sweeps, islands, islands at hard cap, solves with a cap hit] (LEGOPHYS_ISLAND_STOP study).
    pub(crate) static ISLAND_STATS: std::cell::RefCell<[u64; 5]> = const { std::cell::RefCell::new([0; 5]) };
}
/// Read and reset the per-island stopping counters of this thread.
pub fn island_stats_take() -> [u64; 5] {
    ISLAND_STATS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}
/// Islands of a row set: union-find over non-fixed bodies. Returns (row -> island or MAX for rows between two
/// fixed bodies, body -> island or MAX, island count).
fn islands(n: usize, contacts: &[Contact], fixed: &[bool]) -> (Vec<usize>, Vec<usize>, usize) {
    let mut p: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for c in contacts {
        let [a, d] = c.pair;
        if !fixed[a] && !fixed[d] {
            let (ra, rd) = (find(&mut p, a), find(&mut p, d));
            if ra != rd {
                p[ra] = rd;
            }
        }
    }
    let mut id = vec![usize::MAX; n];
    let mut body = vec![usize::MAX; n];
    let mut count = 0;
    let mut row = Vec::with_capacity(contacts.len());
    for c in contacts {
        let [a, d] = c.pair;
        let x = if !fixed[a] { a } else if !fixed[d] { d } else { row.push(usize::MAX); continue };
        let r = find(&mut p, x);
        if id[r] == usize::MAX {
            id[r] = count;
            count += 1;
        }
        row.push(id[r]);
        body[a] = if fixed[a] { body[a] } else { id[r] };
        body[d] = if fixed[d] { body[d] } else { id[r] };
    }
    (row, body, count)
}
fn sepcap() -> bool {
    crate::env_flag!("LEGOPHYS_CONV_NNCG_SEPCAP")
}
/// NNCG safeguard (study): restart a row whose momentum step its projection clips (LEGOPHYS_CONV_NNCG_CLAMP_RESTART=1).
fn clamp_restart() -> bool {
    crate::env_flag!("LEGOPHYS_CONV_NNCG_CLAMP_RESTART")
}
/// NNCG safeguard: number of final momentum-free PGS sweeps before the cap (default 1).
fn nncg_tail() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_CONV_NNCG_TAIL").ok().and_then(|s| s.parse().ok()).unwrap_or(1))
}
/// DIAG: multiply every solve's sweep cap (convergence curves past the production cap).
fn conv_capx() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_CONV_CAPX").ok().and_then(|s| s.parse().ok()).unwrap_or(1))
}
/// Project an impulse onto the row's admissible set: normal >= 0, tangent within mu * normal (0 when speculative).
fn cone_project(x: V, n: V, friction: f64, bias: f64) -> V {
    let load = n.dot(&x).max(0.);
    let tangent = x - n * n.dot(&x);
    let radius = if bias > 0. { 0. } else { friction * load };
    n * load + if tangent.norm_squared() > radius * radius { tangent.normalize() * radius } else { tangent }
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
    mut extra: impl FnMut(&mut [Body], &[Contact]) -> f64,
) -> f64 {
    #[cfg(all(test, feature="python"))]
    stage::record(stage::Event::SolveBegin{limit,tolerance,warm_start,contacts:contacts.len()},||(&*b,stage::ContactView(contacts)));
    let mut factors = Vec::with_capacity(contacts.len());
    let ke_body = crate::env_flag_usize("LEGOPHYS_DIAG_KE_BODY").filter(|&db| db < b.len() && contacts.iter().any(|c| c.pair.contains(&db)));
    let ke_entry = ke_body.map(|db| (db, b[db].velocity, b[db].spin, contacts.iter().map(|c| c.impulse).collect::<Vec<V>>()));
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
    let mut ke_diag = ke_entry.map(|(db, v0, w0, warm)| (db, v0, w0, b[db].velocity, b[db].spin, warm));
    let mut residual = f64::INFINITY;
    let mut sweeps_run = 0usize;
    let conv = conv_mode();
    let limit = limit * conv_capx();
    let nncg = matches!(conv, Conv::Nncg);
    // NNCG state (Silcowski 2012): previous sweep's impulses, search direction, last squared PGS step.
    let mut nn_lam0: Vec<V> = if nncg { contacts.iter().map(|c| c.impulse).collect() } else { Vec::new() };
    let mut nn_p: Vec<V> = if nncg { vec![V::zeros(); contacts.len()] } else { Vec::new() };
    let mut nn_rprev = 0f64;
    let mut nn_iter = 0usize;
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
    if narrow_profile::pair_rows_on() {
        for c in contacts.iter() {
            narrow_profile::pair_row(c.pair, 0);
        }
    }
    // Per-island residual stopping (LEGOPHYS_ISLAND_STOP=<v_tol m/s>, study; off = default PGS bitwise unchanged).
    // Islands = connected components of rows over non-fixed bodies (fixed bodies do not link), so a sweep over one
    // island's rows never reads or writes another island's bodies: stopping an island early is exactly "that island's
    // solve converged". A row's velocity residual is |dlambda| * kn (the relative normal-direction speed change its
    // GS update makes, m/s). Tolerance derivation: an uncorrected relative velocity error dv held for 1 s moves a part
    // dv * 1 s, so dv < 1e-6 m/s keeps it under 1 um/s (LEGOPHYS_ISLAND_STOP=1e-6). An island freezes once every one
    // of its rows is below v_tol in one sweep; it unfreezes if extra() (rolling bound) changes any of its bodies. The
    // sweep cap becomes a safety bound limit * LEGOPHYS_ISLAND_HARDCAP (default 16); islands still active at the cap
    // are counted (island_stats) and, with LEGOPHYS_ISLAND_LOG=1, logged. Hook for a direct small-island solve: an
    // island can be marked frozen before the loop once solved by other means.
    let island_tol = if nncg || contacts.is_empty() { None } else { island_stop() };
    let (row_island, body_island, n_islands) = match island_tol {
        Some(_) => islands(b.len(), contacts, &fixed),
        None => (Vec::new(), Vec::new(), 0),
    };
    let mut frozen = vec![false; n_islands];
    let mut island_res = vec![0f64; n_islands];
    let base_limit = limit;
    let limit = if island_tol.is_some() { limit / conv_capx() * island_hardcap() } else { limit };
    let track = skip_rows || island_tol.is_some();
    for _ in 0..limit {
        sweeps_run += 1;
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepBegin,||());
        if track {
            before.clear();
            before.extend(b.iter().map(|x| (x.velocity, x.spin)));
        }
        // extra() sees the contacts as they stand at the start of the sweep
        // (the live rolling bound reads its loads here).
        residual = extra(b, contacts);
        let extra_res = residual;
        if track {
            for (i, (x, (v0, s0))) in b.iter().zip(&before).enumerate() {
                if !bits_eq(&x.velocity, v0) || !bits_eq(&x.spin, s0) {
                    if skip_rows {
                        version[i] = version[i].wrapping_add(1);
                    }
                    if island_tol.is_some() && body_island[i] != usize::MAX {
                        frozen[body_island[i]] = false;
                    }
                }
            }
        }
        for (ci, (c, (k, m, t, kn_vec))) in contacts.iter_mut().zip(&factors).enumerate() {
            let [a, d] = c.pair;
            if island_tol.is_some() && row_island[ci] != usize::MAX && frozen[row_island[ci]] {
                continue;
            }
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
            // 0.6.14 zero-impulse fast path (off: LEGOPHYS_NO_ZERO_PLUS=1): a
            // row carrying no impulse whose normal load stays 0 has friction
            // radius 0, so its update is exactly zero up to the sign of zero.
            // Store +0 (+0 and -0 are the same impulse) and skip the tangent
            // work and the (no-op) applies.
            if load == 0. && old == 0. && c.impulse == V::zeros() && zero_plus() {
                c.impulse = V::zeros();
                if skip_rows {
                    seen[ci] = (true, version[a], version[d]);
                }
                if prof {
                    narrow_profile::zero_delta(true);
                    narrow_profile::zero_plus_hit();
                }
                continue;
            }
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
            let radius = if c.bias > 0. { 0. } else { c.friction * load };
            let next = n * load
                + if tangent.norm_squared() > radius * radius {
                    tangent.normalize() * radius
                } else {
                    tangent
                };
            // Convergence-study modes (LEGOPHYS_CONV): the residual is always the plain projected-GS step.
            let gs_sq = (next - c.impulse).norm_squared();
            let next = match conv {
                Conv::Sor(w) => cone_project(c.impulse + (next - c.impulse) * w, n, c.friction, c.bias),
                _ => next,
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
            residual = residual.max(gs_sq);
            if island_tol.is_some() && row_island[ci] != usize::MAX {
                let r = &mut island_res[row_island[ci]];
                *r = r.max(gs_sq.sqrt() / m);
            }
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
            if narrow_profile::pair_rows_on() {
                narrow_profile::pair_row(c.pair, 1);
                if delta != V::zeros() {
                    narrow_profile::pair_row(c.pair, 2);
                }
            }
        }
        if nncg && residual > tolerance * tolerance && sweeps_run + nncg_tail() < limit {
            // NNCG momentum (Silcowski): shared core, see nncg_momentum. Safeguard: a solve always ends on plain PGS
            // sweeps (no momentum once converged or in the last LEGOPHYS_CONV_NNCG_TAIL sweeps before the cap), so a
            // momentum push past a unilateral/speculative row is corrected before the result is used.
            let mut imp: Vec<V> = contacts.iter().map(|c| c.impulse).collect();
            {
                let rows: &[Contact] = contacts;
                nncg_momentum(&mut imp, &mut nn_lam0, &mut nn_p, &mut nn_rprev, nn_iter,
                    |ci, x| cone_project(x, rows[ci].normal, rows[ci].friction, rows[ci].bias),
                    |ci, d| {
                        let [a, e] = rows[ci].pair;
                        let n = rows[ci].normal;
                        // Separation cap (LEGOPHYS_CONV_NNCG_SEPCAP=1): momentum may not raise the normal impulse of a
                        // row that is not approaching (n.v + bias >= 0); its tangential momentum is kept.
                        let d = if sepcap() && n.dot(&d) > 0. {
                            let vn = n.dot(&(b[e].speed(rows[ci].arms[1]) - b[a].speed(rows[ci].arms[0]))) + rows[ci].bias;
                            if vn >= 0. { d - n * n.dot(&d) } else { d }
                        } else {
                            d
                        };
                        if d == V::zeros() {
                            return d;
                        }
                        if !fixed[a] {
                            b[a].apply(rows[ci].arms[0], -d);
                        }
                        if !fixed[e] {
                            b[e].apply(rows[ci].arms[1], d);
                        }
                        if skip_rows {
                            version[a] = version[a].wrapping_add(1);
                            version[e] = version[e].wrapping_add(1);
                            seen[ci].0 = false;
                        }
                        d
                    });
            }
            for (c, x) in contacts.iter_mut().zip(&imp) {
                c.impulse = *x;
            }
            nn_iter += 1;
        }
        if prof {
            narrow_profile::curve(sweeps_run - 1, residual, worst.1);
            worst = (-1., [0, 0]);
        }
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepEnd{max_update_squared:residual},||());
        if let Some(vt) = island_tol {
            let mut active = 0usize;
            for (f, r) in frozen.iter_mut().zip(island_res.iter_mut()) {
                if !*f && *r < vt {
                    *f = true;
                }
                active += !*f as usize;
                *r = 0.;
            }
            // extra() (arm joints, rolling bound) keeps its own residual stop within the ORIGINAL sweep limit: frozen
            // islands must not end the solve while extra() is still moving, and extra() must not drive the solve to
            // the island hard cap (the hard cap is for contact islands only).
            if active == 0 && (extra_res <= tolerance * tolerance || sweeps_run >= base_limit) {
                break;
            }
            continue;
        }
        if residual <= tolerance * tolerance {
            break;
        }
    }
    {
        let hit = if island_tol.is_some() { frozen.iter().filter(|f| !**f).count() } else { 0 };
        ISLAND_STATS.with(|s| {
            let mut s = s.borrow_mut();
            s[0] += 1;
            s[1] += sweeps_run as u64;
            s[2] += n_islands as u64;
            s[3] += hit as u64;
            s[4] += (hit > 0) as u64;
        });
        if hit > 0 && crate::env_flag!("LEGOPHYS_ISLAND_LOG") {
            eprintln!("ISLAND_CAP hit: {hit}/{n_islands} islands active after {sweeps_run} sweeps ({} rows)", contacts.len());
        }
    }
    let returned_update_norm=residual.sqrt();
    if let Some((db, v0, w0, v1, w1, warm)) = ke_diag.take() {
        let ke = |v: V, w: V| 0.5 * v.norm_squared() / b[db].inverse_mass.max(1e-300) + 0.5 * w.norm_squared() * 0.; // linear KE only
        eprintln!("KEDIAG body {db} entry v {:.4?} |v| {:.4} w {:.3} | after_warm v {:.4?} |v| {:.4} w {:.3} | end v {:.4?} |v| {:.4} w {:.3} | KE entry {:.4e} warm {:.4e} end {:.4e}",
            v0.as_slice(), v0.norm(), w0.norm(), v1.as_slice(), v1.norm(), w1.norm(), b[db].velocity.as_slice(), b[db].velocity.norm(), b[db].spin.norm(),
            ke(v0, w0), ke(v1, w1), ke(b[db].velocity, b[db].spin));
        let (sw, sf) = contacts.iter().enumerate().filter(|(_, c)| c.pair.contains(&db))
            .fold((0f64, 0f64), |(x, y), (i, c)| (x + c.normal.dot(&warm[i]).max(0.), y + c.normal.dot(&c.impulse).max(0.)));
        eprintln!("KESUM body {db} warm_sum {sw:.4e} end_sum {sf:.4e} growth {:.4}", sf / sw.max(1e-300));
        let mut rows: Vec<(usize, f64)> = contacts.iter().enumerate().filter(|(_, c)| c.pair.contains(&db)).map(|(i, c)| (i, c.impulse.norm().max(warm[i].norm()))).collect();
        rows.sort_by(|x, y| y.1.total_cmp(&x.1));
        for &(i, _) in rows.iter().take(12) {
            let c = &contacts[i];
            let sgn = if c.pair[1] == db { 1. } else { -1. };
            eprintln!("KEROW {:?} n {:.3?} bias {:.4e} warm_n {:.4e} final_n {:.4e} final_t {:.4e} dv_on_body_n {:.4e}",
                c.pair, c.normal.as_slice(), c.bias, c.normal.dot(&warm[i]), c.normal.dot(&c.impulse),
                (c.impulse - c.normal * c.normal.dot(&c.impulse)).norm(), sgn * c.normal.dot(&c.impulse) * b[db].inverse_mass);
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
