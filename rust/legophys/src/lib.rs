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

fn bits_eq(x: &V, y: &V) -> bool {
    x.x.to_bits() == y.x.to_bits() && x.y.to_bits() == y.y.to_bits() && x.z.to_bits() == y.z.to_bits()
}
thread_local! {
    /// LEGOPHYS_NO_ROW_SKIP=1 restores the full sweep (A/B identity checks).
    static SKIP_DISABLED: std::cell::Cell<bool> =
        std::cell::Cell::new(std::env::var("LEGOPHYS_NO_ROW_SKIP").is_ok_and(|v| v == "1"));
}

fn resid_tol() -> Option<f64> {
    static S: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_RESID_TOL").ok().and_then(|s| s.parse().ok()).filter(|t: &f64| *t > 0.))
}
fn resid_cap() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_RESID_CAP").ok().and_then(|s| s.parse().ok()).filter(|&c: &usize| c >= 1).unwrap_or(4))
}
fn diag_sweeps() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_DIAG_SWEEPS").is_some())
}

/// Max complementarity residual over the rows, in velocity units:
/// normal |min(slack, lambda_n * k_n)| with slack = n.v_rel + bias; Coulomb:
/// sticking rows (|t| < mu lambda_n) |v_t|, sliding rows the part of v_t not
/// opposite to the friction impulse.
fn complementarity_residual(b: &[Body], contacts: &[Contact], factors: &[(M, f64, (V, V, [f64; 3]), V)]) -> f64 {
    let mut worst = 0f64;
    for (c, f) in contacts.iter().zip(factors) {
        let v = b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0]);
        let n = c.normal;
        let vn = n.dot(&v);
        let ln = n.dot(&c.impulse);
        let rn = (vn + c.bias).min(ln / f.1).abs();
        let vt = v - n * vn;
        let ti = c.impulse - n * ln;
        let cap = c.friction * ln.max(0.);
        let rt = if ln <= 0. || c.bias > 0. {
            // Speculative rows carry no friction by design (radius 0).
            0.
        } else if ti.norm() < cap * (1. - 1e-6) {
            vt.norm()
        } else {
            let d = ti / ti.norm().max(1e-300);
            (vt + d * vt.norm()).norm()
        };
        worst = worst.max(rn).max(rt);
    }
    worst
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
    // DIAG LEGOPHYS_RESID_TOL=tol (velocity units, mm/s): residual-driven
    // stopping. Sweep until the max complementarity residual (normal and
    // Coulomb) is <= tol, checked every 4 sweeps, up to LEGOPHYS_RESID_CAP x
    // the sweep budget (default 4); the update-size early exit is disabled.
    let resid_tol = resid_tol();
    let cap = if resid_tol.is_some() { limit * resid_cap() } else { limit };
    let mut last_resid = f64::NAN;
    for _ in 0..cap {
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
            let radius = if c.bias > 0. { 0. } else { c.friction * load };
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
        rolling::publish_loads(contacts, b);
        if let Some(tol) = resid_tol {
            if sweeps_run % 4 == 0 || sweeps_run == cap {
                last_resid = complementarity_residual(b, contacts, &factors);
                if last_resid <= tol {
                    break;
                }
            }
            continue;
        }
        if residual <= tolerance * tolerance {
            break;
        }
    }
    if diag_sweeps() {
        let r = if last_resid.is_nan() { complementarity_residual(b, contacts, &factors) } else { last_resid };
        eprintln!("SOLVESWEEPS rows {} sweeps {sweeps_run} limit {limit} cap {cap} resid {r:.3e}", contacts.len());
        if r > 1. {
            let mut best = (0f64, 0usize, "");
            for (i, (c, f)) in contacts.iter().zip(&factors).enumerate() {
                let v = b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0]);
                let n = c.normal;
                let vn = n.dot(&v);
                let ln = n.dot(&c.impulse);
                let rn = (vn + c.bias).min(ln / f.1).abs();
                let vt = v - n * vn;
                let ti = c.impulse - n * ln;
                let capf = c.friction * ln.max(0.);
                let (rt, kind_t) = if ln <= 0. || c.bias > 0. { (0., "") } else if ti.norm() < capf * (1. - 1e-6) { (vt.norm(), "stick") } else {
                    let d = ti / ti.norm().max(1e-300);
                    ((vt + d * vt.norm()).norm(), "slide")
                };
                let spec = if c.bias > 0. { "spec" } else { "touch" };
                let (one, kind) = if rn >= rt { (rn, "normal") } else { (rt, kind_t) };
                if one > best.0 {
                    best = (one, i, if spec == "spec" { match kind { "normal" => "normal-spec", "stick" => "stick-spec", _ => "slide-spec" } } else { match kind { "normal" => "normal-touch", "stick" => "stick-touch", _ => "slide-touch" } });
                }
            }
            let c = &contacts[best.1];
            eprintln!("WORSTKIND {} resid {:.3e} pair {:?} fixed0 {} fixed1 {}", best.2, best.0, c.pair,
                b[c.pair[0]].inverse_mass == 0., b[c.pair[1]].inverse_mass == 0.);
            let (b0, b1) = (&b[c.pair[0]], &b[c.pair[1]]);
            eprintln!("WORSTBODY nb {} v0 {:.3?} w0 {:.3?} v1 {:.3?} w1 {:.3?} arm0 {:.2} arm1 {:.2} n {:.3?} bias {:.3e} imp {:.3e}",
                b.len(), b0.velocity, b0.spin, b1.velocity, b1.spin, c.arms[0].norm(), c.arms[1].norm(), c.normal, c.bias, c.impulse.norm());
        }
        if r > 1e9 {
            for (i, (c, f)) in contacts.iter().zip(&factors).enumerate() {
                let one = complementarity_residual(b, std::slice::from_ref(c), std::slice::from_ref(f));
                if one > 0.5 * r {
                    let v = b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0]);
                    let vn = c.normal.dot(&v);
                    let ln = c.normal.dot(&c.impulse);
                    let ti = (c.impulse - c.normal * ln).norm();
                    eprintln!("WORSTROW {i} pair {:?} bias {:.3e} vn {:.3e} ln {:.3e} |t| {:.3e} mu*ln {:.3e} vt {:.3e} resid {:.3e} invm {:.2e}/{:.2e}",
                        c.pair, c.bias, vn, ln, ti, c.friction * ln, (v - c.normal * vn).norm(), one,
                        b[c.pair[0]].inverse_mass, b[c.pair[1]].inverse_mass);
                }
            }
        }
    }
    let returned_update_norm=residual.sqrt();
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
