#[cfg(test)]
mod annular_checks;
mod stick_exact;
mod stick_filter;
pub mod arm;
mod cold_static;
mod depen;
mod fast_rows;
mod newton;

mod cone;
mod soft;
mod spin_predict;
pub mod collision;
mod face_clip;
mod flat_patch;
mod hull_support;
mod face_normal;
pub(crate) mod seam;
#[cfg(test)]
mod contact_checks;
mod narrow_profile;
mod guarded;
mod helpers;
mod fast_touch;
mod poly_roots;
#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod impulse_ledger;
pub mod pile;
mod rolling;
pub mod settlement;
mod static_manifold;
mod support_witness;
mod cap_contact;
mod stud_fillet;
pub mod tube;
use rapier3d::na::{Matrix3, Vector3};
type V = Vector3<f64>;
type M = Matrix3<f64>;

/// Whether a boolean switch value means ON: set and not one of the explicit
/// "off" spellings (0, false, off, no; case-insensitive, surrounding
/// whitespace ignored). Previously any value, including "0", meant ON.
pub(crate) fn flag_value_on(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_some_and(|s| {
        let s = s.to_string_lossy();
        !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    })
}

/// `flag_value_on` for an environment variable, read live.
pub(crate) fn env_on(name: &str) -> bool {
    flag_value_on(std::env::var_os(name).as_deref())
}

/// The agreed exact configuration (coordinator): one named preset so harnesses and gates
/// cannot silently drop a flag (e.g. PROJ_SAFETY_UM, whose absence disables projection
/// entirely under NO_PROJ). Individual variables already set in the environment override it.
pub const PROFILE_EXACT: &[(&str, &str)] = &[
    ("LEGOPHYS_DIAG_NO_PROJ", "1"),
    ("LEGOPHYS_PROJ_SAFETY_UM", "150"),
    ("LEGOPHYS_STICK_FIRST", "1"),
    ("LEGOPHYS_STICK_NNCG", "1"),
    ("LEGOPHYS_STICK_EXACT", "1"),
    ("LEGOPHYS_STICK_DESAXCE", "30"),
    ("LEGOPHYS_STICK_DS_STARTS", "abc"),
    ("LEGOPHYS_STICK_NOREFINE", "1"),
    ("LEGOPHYS_INITIAL_REPAIR", "1"),
];

/// Every variable that shapes the stick/exact path, reported in the effective-config line.
const CONFIG_KEYS: &[&str] = &[
    "LEGOPHYS_DIAG_NO_PROJ", "LEGOPHYS_PROJ_SAFETY_UM", "LEGOPHYS_PROJ_SAFETY_NOLATCH", "LEGOPHYS_STICK_FIRST",
    "LEGOPHYS_STICK_NNCG", "LEGOPHYS_STICK_EXACT", "LEGOPHYS_STICK_DESAXCE", "LEGOPHYS_STICK_DS_STARTS",
    "LEGOPHYS_STICK_NOREFINE", "LEGOPHYS_STICK_COLLAPSE", "LEGOPHYS_STICK_SKIP_CERTIFIED", "LEGOPHYS_STICK_DS_THETA",
    "LEGOPHYS_STICK_SWEEPS", "LEGOPHYS_STICK_R1", "LEGOPHYS_STICK_R2", "LEGOPHYS_STICK_DYN_FRAC", "LEGOPHYS_MERGE_SUM_WARM",
    "LEGOPHYS_GEN_SETTLE_SWITCH", "LEGOPHYS_INITIAL_REPAIR",
    "LEGOPHYS_REST_REUSE", "LEGOPHYS_REST_LIMIT", "LEGOPHYS_STILL_PAIRS", "LEGOPHYS_NO_SLEEP", "LEGOPHYS_GRIP_SWEEPS", "LEGOPHYS_GRIP_TOL", "LEGOPHYS_FAST_ROWS", "LEGOPHYS_STICK_FILTER", "LEGOPHYS_GRIP_LOCAL", "LEGOPHYS_GRIP_SETTLED", "LEGOPHYS_NEWTON", "LEGOPHYS_NEWTON_FIRST", "LEGOPHYS_NEWTON_STEPS", "LEGOPHYS_NEWTON_SWEEPS", "LEGOPHYS_NEWTON_SETTLED", "LEGOPHYS_NEWTON_AGAIN", "LEGOPHYS_NEWTON_SUBSTEPS", "LEGOPHYS_REALTIME", "LEGOPHYS_SOFT_K", "LEGOPHYS_SOFT_EASE", "LEGOPHYS_SOFT_STEPS", "LEGOPHYS_SOFT_SETTLED", "LEGOPHYS_SUBSTEP_SWEEPS",
];

static EFFECTIVE_CONFIG: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Apply LEGOPHYS_PROFILE (currently only `exact`; `default`/unset = no preset) once, before any
/// flag is read, and return the effective-config line. Unknown profile names are an error so a
/// typo cannot silently run the default engine.
pub fn apply_profile() -> Result<&'static str, String> {
    if let Some(s) = EFFECTIVE_CONFIG.get() {
        return Ok(s);
    }
    let profile = std::env::var("LEGOPHYS_PROFILE").unwrap_or_default();
    let preset: &[(&str, &str)] = match profile.as_str() {
        "" | "default" => &[],
        "exact" => PROFILE_EXACT,
        other => return Err(format!("unknown LEGOPHYS_PROFILE={other:?} (known: default, exact)")),
    };
    let mut overridden = vec![];
    for (k, v) in preset {
        match std::env::var(k) {
            Ok(cur) if cur != *v => overridden.push(format!("{k}={cur}")),
            Ok(_) => {}
            // Module init runs before any engine thread exists, so set_var is race-free here.
            Err(_) => std::env::set_var(k, v),
        }
    }
    let set: Vec<String> = CONFIG_KEYS.iter().filter_map(|k| std::env::var(k).ok().map(|v| format!("{}={v}", k.trim_start_matches("LEGOPHYS_")))).collect();
    let line = format!(
        "LEGOPHYS_CONFIG version={} profile={} {}{}",
        env!("CARGO_PKG_VERSION"),
        if profile.is_empty() { "default" } else { &profile },
        if set.is_empty() { "(stock)".to_string() } else { set.join(" ") },
        if overridden.is_empty() { String::new() } else { format!(" overrides=[{}]", overridden.join(",")) }
    );
    Ok(EFFECTIVE_CONFIG.get_or_init(|| line))
}

#[cfg(test)]
#[test]
fn profile_exact_lists_the_agreed_config() {
    let keys: Vec<&str> = PROFILE_EXACT.iter().map(|x| x.0).collect();
    assert!(keys.contains(&"LEGOPHYS_PROJ_SAFETY_UM"), "the exact profile must carry the safety threshold");
    assert!(PROFILE_EXACT.iter().all(|(k, _)| CONFIG_KEYS.contains(k)), "every preset key is reported");
}

#[cfg(test)]
#[test]
fn env_flag_off_spellings_mean_off() {
    use std::ffi::OsStr;
    for off in ["0", "false", "FALSE", "off", "Off", "no", " 0 "] {
        assert!(!flag_value_on(Some(OsStr::new(off))), "{off:?} must be OFF");
    }
    for on in ["1", "true", "yes", "on", "", "2"] {
        assert!(flag_value_on(Some(OsStr::new(on))), "{on:?} must be ON");
    }
    assert!(!flag_value_on(None));
    // The macro path (live read under cfg(test)).
    std::env::set_var("LEGOPHYS_TEST_ENV_FLAG_FOOTGUN", "0");
    assert!(!env_flag!("LEGOPHYS_TEST_ENV_FLAG_FOOTGUN"));
    std::env::set_var("LEGOPHYS_TEST_ENV_FLAG_FOOTGUN", "1");
    assert!(env_flag!("LEGOPHYS_TEST_ENV_FLAG_FOOTGUN"));
    std::env::remove_var("LEGOPHYS_TEST_ENV_FLAG_FOOTGUN");
    assert!(!env_flag!("LEGOPHYS_TEST_ENV_FLAG_FOOTGUN"));
}

/// Diagnostic env switches read once per process (hot-path `env::var_os`
/// takes the environment lock on every call). Same semantics for switches
/// set before the process starts, which is how every caller uses them.
/// ON = set to anything but 0/false/off/no (`flag_value_on`).
macro_rules! env_flag {
    ($name:literal) => {{
        // Unit tests toggle some switches at runtime (face_clip, tube): read live there.
        #[cfg(test)]
        let v = crate::env_on($name);
        #[cfg(not(test))]
        let v = {
            static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *S.get_or_init(|| crate::env_on($name))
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
    if manifolds
        .iter()
        .any(|m| m.points.iter().any(|p| p.dist < -0.03))
    {
        manifolds.clear();
        *workspace = None;
        guarded::manifolds(&hull_support::Dispatcher, relative, first.as_ref(), second.as_ref(), 0., manifolds, workspace);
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
    use rapier3d::parry::query::ContactManifold;
    let rel32 = relative.cast();
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    guarded::manifolds(&hull_support::Dispatcher, &rel32, first.as_ref(), second.as_ref(), 0., &mut manifolds, &mut None);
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
    deepest_contacts_per_leaf(first, second, first_annuli, second_annuli, relative)
        .into_iter()
        .fold(None, |best: Option<(u32, u32, f64, V, rapier3d::na::Point3<f64>)>, c| match best {
            Some(b) if b.2 >= c.2 => Some(b),
            _ => Some(c),
        })
        .map(|(_, _, d, n, p)| (d, n, p))
}

/// Deepest point of each leaf pair (subshape1, subshape2, depth > 0, normal,
/// point in body-1 frame) after the same parry + tube refinement as
/// `deepest_contact_with_annuli` (which is the max over this list).
pub(crate) fn deepest_contacts_per_leaf(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    first_annuli: &collision::Annuli,
    second_annuli: &collision::Annuli,
    relative: &rapier3d::na::Isometry3<f64>,
) -> Vec<(u32, u32, f64, V, rapier3d::na::Point3<f64>)> {
    use rapier3d::parry::query::ContactManifold;
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    guarded::manifolds(&hull_support::Dispatcher, &relative.cast(), first.as_ref(), second.as_ref(), 0., &mut manifolds, &mut None);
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
    let mut out = Vec::new();
    for m in manifolds {
        let local = m.subshape_pos1.unwrap_or_default();
        let mut deepest = 0.;
        let mut result = None;
        for point in m.points {
            if point.dist < deepest {
                deepest = point.dist;
                result = Some((
                    m.subshape1,
                    m.subshape2,
                    -f64::from(deepest),
                    (local.rotation * m.local_n1).cast::<f64>().normalize(),
                    (local * point.local_p1).cast::<f64>(),
                ));
            }
        }
        out.extend(result);
    }
    out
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
    /// Stick paths (lib.rs stick_first) own velocities and record the impulses that produced
    /// them in `impulse` (ledger); the PGS warm start for the next solve is kept here.
    pub warm: Option<V>,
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

/// One implicit step per tick with slightly soft contacts (pile/realtime.rs). LEGOPHYS_REALTIME=0 takes the older step.
/// The unit tests of the older step run without this one unless they ask for it.
pub(crate) fn realtime() -> bool {
    if cfg!(test) {
        return env_flag!("LEGOPHYS_REALTIME");
    }
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_REALTIME").map_or(true, |v| v != "0"))
}
/// The real-time step solves the joints' dry friction together with the contacts; LEGOPHYS_SOFT_JOINTS=0: before them.
pub(crate) fn joints_in_solve() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    realtime() && *S.get_or_init(|| std::env::var("LEGOPHYS_SOFT_JOINTS").map_or(true, |v| v != "0"))
}

/// 0.6.14 zero-impulse fast path; LEGOPHYS_NO_ZERO_PLUS=1 restores the full row update.
fn zero_plus() -> bool {
    !crate::env_flag!("LEGOPHYS_NO_ZERO_PLUS")
}
fn bits_eq(x: &V, y: &V) -> bool {
    x.x.to_bits() == y.x.to_bits() && x.y.to_bits() == y.y.to_bits() && x.z.to_bits() == y.z.to_bits()
}
thread_local! {
    /// LEGOPHYS_NO_ROW_SKIP=1 restores the full sweep (A/B identity checks).
    static SKIP_DISABLED: std::cell::Cell<bool> =
        std::cell::Cell::new(std::env::var("LEGOPHYS_NO_ROW_SKIP").is_ok_and(|v| v == "1"));
}

thread_local! {
    /// B: bodies the stick/exact path must not touch (e.g. bodies with arm/jaw rows in `extra`,
    /// whose joint dynamics the CCP cannot see). Set by the caller for the next solve_with;
    /// a non-empty mask also stops stick_first from running `extra` inside its CCP sweeps.
    pub(crate) static STICK_EXCLUDE: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// perf: process-wide runtime switch to the stock solver (World.set_stock_override).
static STOCK_OVERRIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) fn set_stock_override(on: bool) {
    STOCK_OVERRIDE.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub(crate) fn stock_override() -> bool {
    STOCK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// DIAG (B, stick-first): LEGOPHYS_STICK_FIRST=1.
fn stick_first_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !stock_override() && *S.get_or_init(|| std::env::var("LEGOPHYS_STICK_FIRST").is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "false" | "off" | "no")))
}

fn exact_on() -> bool {
    !stock_override() && std::env::var("LEGOPHYS_STICK_EXACT").is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "false" | "off" | "no"))
}

thread_local! {
    /// Groups (root, pieces) whose exact sticking solution was accepted last time. Asking the filter whether they
    /// slide would most likely be in vain. It is only asked to save time, so this never changes a result.
    static HELD: std::cell::RefCell<std::collections::HashSet<(usize, usize)>> = Default::default();
}

thread_local! {
    /// (substep index, substep count) of the pile solve in progress; (0, 1) outside substepping.
    pub(crate) static SUBSTEP: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 1)) };
    /// perf LEGOPHYS_STICK_SKIP_CERTIFIED: islands (sorted dynamic body set) the exact path certified on its last
    /// run, with their row signature (hash of sorted (pair, speculative)).
    static CERTIFIED: std::cell::RefCell<std::collections::HashMap<Vec<usize>, u64>> = std::cell::RefCell::new(std::collections::HashMap::new());
    /// perf LEGOPHYS_STICK_COLLAPSE: bodies whose island stick_first rejected (reverted) in its last call.
    pub(crate) static STICK_REJECTED: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
    /// perf LEGOPHYS_STICK_COLLAPSE: bodies advanced once per tick in the solve in progress (set by pile.rs at s = 0).
    pub(crate) static COLLAPSED_NOW: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}
/// perf study LEGOPHYS_STICK_EXACT_PER_TICK=last|first: run the exact (interior-point) path on one substep per
/// tick only; on the other substeps the island keeps the iterative/PGS result exactly as a rejected island does.
/// Island keys exactly as stick_first computes them: union-find over rows between non-fixed bodies (fixed =
/// zero inverse mass and inertia); key = (sorted dynamic bodies, hash of sorted (pair, speculative)). Returns
/// (root per body, key per root or None).
pub(crate) fn island_keys(b: &[Body], contacts: &[Contact]) -> (Vec<usize>, Vec<Option<(Vec<usize>, u64)>>) {
    use std::hash::{Hash, Hasher};
    let nb = b.len();
    let fixed: Vec<bool> = b.iter().map(|x| x.inverse_mass == 0. && x.inverse_inertia.iter().all(|e| *e == 0.)).collect();
    let mut parent: Vec<usize> = (0..nb).collect();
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
            let (ra, rd) = (find(&mut parent, a), find(&mut parent, d));
            parent[ra] = rd;
        }
    }
    let root: Vec<usize> = (0..nb).map(|i| find(&mut parent, i)).collect();
    let mut sig: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); nb];
    for c in contacts {
        let owner = if !fixed[c.pair[0]] { c.pair[0] } else { c.pair[1] };
        if !fixed[owner] {
            sig[root[owner]].push((c.pair[0], c.pair[1], c.bias > 0.));
        }
    }
    let keys = (0..nb)
        .map(|r| {
            if fixed[r] || root[r] != r {
                return None;
            }
            let bodies: Vec<usize> = (0..nb).filter(|&i| !fixed[i] && root[i] == r).collect();
            let mut s = std::mem::take(&mut sig[r]);
            s.sort_unstable();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            Some((bodies, h.finish()))
        })
        .collect();
    (root, keys)
}
fn certify_on() -> bool {
    crate::env_on("LEGOPHYS_STICK_SKIP_CERTIFIED") || collapse_on()
}
/// Collapsed islands with speculative rows use the full-tick allowance gap/dt (default on; LEGOPHYS_STICK_COLLAPSE_NOSPEC=1 excludes them).
fn collapse_spec_ok() -> bool {
    std::env::var_os("LEGOPHYS_STICK_COLLAPSE_NOSPEC").is_none()
}
pub(crate) fn collapse_on() -> bool {
    crate::env_on("LEGOPHYS_STICK_COLLAPSE") && exact_on()
}
/// perf LEGOPHYS_STICK_COLLAPSE: dynamic bodies of islands the exact path certified on its last run with an
/// unchanged key and no speculative row; these advance once per tick (pile.rs substep loop).
pub(crate) fn collapse_bodies(b: &[Body], contacts: &[Contact], k: usize) -> Vec<bool> {
    let (root, keys) = island_keys(b, contacts);
    let nb = b.len();
    let mut spec = vec![false; nb];
    // LEGOPHYS_STICK_COLLAPSE_SPEC_LIMIT=1 (B option 2): an island with a speculative row that would close its gap
    // within the tick at the current approach speed (-v_n dt > gap, i.e. -v_n k > bias with bias = gap/h) is not
    // collapsed; other speculative islands may collapse.
    let limit = crate::env_on("LEGOPHYS_STICK_COLLAPSE_SPEC_LIMIT");
    for c in contacts {
        if c.bias > 0. {
            let closing = if limit {
                let x = b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0]);
                -c.normal.dot(&x) * k as f64 > c.bias
            } else {
                true
            };
            if closing {
                spec[root[c.pair[0]]] = true;
                spec[root[c.pair[1]]] = true;
            }
        }
    }
    let spec_ok = collapse_spec_ok() && !limit;
    CERTIFIED.with(|m| {
        let m = m.borrow();
        if std::env::var_os("LEGOPHYS_DIAG_STICK_FIRST").is_some() {
            let present = keys.iter().filter(|k| k.is_some()).count();
            let in_map = keys.iter().filter(|k| k.as_ref().is_some_and(|(b, _)| m.contains_key(b))).count();
            let matched = keys.iter().filter(|k| k.as_ref().is_some_and(|(b, s)| m.get(b) == Some(s))).count();
            let nspec = (0..nb).filter(|&r| keys[r].is_some() && spec[r]).count();
            eprintln!("COLLAPSEKEYS islands {present} bodyset_known {in_map} matched {matched} spec_islands {nspec} map {}", m.len());
        }
        let ok: Vec<bool> = (0..nb)
            .map(|r| keys[r].as_ref().is_some_and(|(k, s)| (!spec[r] || spec_ok) && m.get(k) == Some(s)))
            .collect();
        (0..nb).map(|i| keys[root[i]].is_some() && ok[root[i]] && keys[root[i]].as_ref().unwrap().0.contains(&i)).collect()
    })
}
fn exact_this_substep() -> bool {
    let (s, k) = SUBSTEP.with(|x| x.get());
    match std::env::var("LEGOPHYS_STICK_EXACT_PER_TICK").as_deref() {
        Ok("last") => s + 1 == k,
        Ok("first") => s == 0,
        _ => true,
    }
}

/// Stick-first (maximal dissipation when a static solution exists).
///
/// Coulomb PGS can converge to a valid *sliding* fixed point although a
/// sticking solution also exists (s203 wedge: LP over the engine's own rows
/// holds at 0.86 of the cone, PGS slides at t/n = mu for any sweep count).
/// After PGS, this runs the convex cone-complementarity problem
/// (Anitescu/Tasora: min 1/2 l'Al + b'l, l in the Coulomb cone, i.e.
/// minimum kinetic energy = maximal dissipation) on the same rows with exact
/// joint cone projection, starting from the PGS impulses. Its minimiser is
/// unique in velocity. Per island (dynamic bodies joined by rows) the CCP
/// result is accepted only if it is ALSO a Coulomb solution: every loaded
/// row sticks (|v_rel| <= tol) and no row penetrates. There the two models
/// coincide exactly, so nothing about sliding friction changes; otherwise
/// the island keeps the PGS result. Speculative rows (bias > 0) stay
/// frictionless, as in PGS.
///
/// tol = 1e-4 mm/s (0.1 um/s): a 5 s hold accrues <= 0.5 um, 100x below the
/// 50 um creep limits and 50x below the 5 um skin, and 5e4x below the
/// per-substep gravity increment (9810 mm/s^2 * 0.5 ms = 4.9 mm/s).
fn stick_first(
    b: &mut [Body],
    contacts: &mut [Contact],
    factors: &[(M, f64, (V, V, [f64; 3]), V)],
    limit: usize,
    extra: &mut impl FnMut(&mut [Body], &[Contact]) -> f64,
) {
    // LEGOPHYS_STICK_NO_EXTRA: CCP sweeps skip the extra rows (rolling), as in the first prototype.
    let exclude: Vec<bool> = STICK_EXCLUDE.with(|e| std::mem::take(&mut *e.borrow_mut()));
    let with_extra = std::env::var_os("LEGOPHYS_STICK_NO_EXTRA").is_none() && !exclude.iter().any(|x| *x);
    const TOL: f64 = 1e-4;
    let diag = std::env::var_os("LEGOPHYS_DIAG_STICK_FIRST").is_some();
    // perf stage profile (LEGOPHYS_STICK_STAGE=1): one STICKSTAGE line per call.
    // stg = [ccp_s, exact_first_s, desaxce_s, n_exact_first, n_desaxce_solves, n_starts_iterated, n_bad_islands, n_islands]
    let stage_on = std::env::var_os("LEGOPHYS_STICK_STAGE").is_some();
    let stage_t0 = std::time::Instant::now();
    let mut stg = [0f64; 8];
    let nb = b.len();
    let fixed: Vec<bool> = b.iter().map(|x| x.inverse_mass == 0. && x.inverse_inertia.iter().all(|e| *e == 0.)).collect();
    // Islands of non-fixed bodies (fixed for the whole call).
    let mut parent: Vec<usize> = (0..nb).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for c in contacts.iter() {
        let [a, d] = c.pair;
        if !fixed[a] && !fixed[d] {
            let (ra, rd) = (find(&mut parent, a), find(&mut parent, d));
            parent[ra] = rd;
        }
    }
    let root: Vec<usize> = (0..nb).map(|i| find(&mut parent, i)).collect();
    let mut excluded_root = vec![false; nb];
    for (i, &x) in exclude.iter().enumerate().take(nb) {
        if x && !fixed[i] {
            excluded_root[root[i]] = true;
        }
    }
    // An excluded island always keeps its PGS result, whatever comes out below: with no other island there is nothing
    // to find out. (Every group the arm touches is excluded, and it is usually the only one left to solve.)
    let decided = |c: &Contact| {
        let owner = if !fixed[c.pair[0]] { c.pair[0] } else { c.pair[1] };
        fixed[owner] || excluded_root[root[owner]]
    };
    if !collapse_on() && !diag && contacts.iter().all(decided) {
        return;
    }
    let saved_b: Vec<(V, V)> = b.iter().map(|x| (x.velocity, x.spin)).collect();
    let saved_c: Vec<V> = contacts.iter().map(|c| c.impulse).collect();
    // Per-row local basis and safe block step 1/lambda_max(B'KB).
    let rows: Vec<([V; 3], f64)> = contacts
        .iter()
        .zip(factors)
        .map(|(c, (k, _, (t1, t2, _), _))| {
            let basis = [c.normal, *t1, *t2];
            let mut a = M::zeros();
            for i in 0..3 {
                for j in 0..3 {
                    a[(i, j)] = basis[i].dot(&(k * basis[j]));
                }
            }
            let lmax = a.symmetric_eigenvalues().max();
            (basis, if lmax > 0. && lmax.is_finite() { 1. / lmax } else { 0. })
        })
        .collect();
    let local = |c: &Contact, bs: &[V; 3], x: V| V::new(bs[0].dot(&x), bs[1].dot(&x), bs[2].dot(&x));
    let limit = std::env::var("LEGOPHYS_STICK_SWEEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(limit);
    let nncg = crate::env_on("LEGOPHYS_STICK_NNCG");
    let mut lam0: Vec<V> = contacts.iter().map(|c| c.impulse).collect();
    let mut p = vec![V::zeros(); contacts.len()];
    let mut rprev = 0f64;
    let cone = |c: &Contact, bs: &[V; 3], w: V| -> V {
        let x = V::new(bs[0].dot(&w), bs[1].dot(&w), bs[2].dot(&w));
        let l = if c.bias > 0. {
            V::new(x.x.max(0.), 0., 0.)
        } else {
            let mu = c.friction;
            let tn = (x.y * x.y + x.z * x.z).sqrt();
            if tn <= mu * x.x {
                x
            } else if mu * tn <= -x.x {
                V::zeros()
            } else {
                let s = (x.x + mu * tn) / (1. + mu * mu);
                V::new(s, mu * s * x.y / tn, mu * s * x.z / tn)
            }
        };
        bs[0] * l.x + bs[1] * l.y + bs[2] * l.z
    };
    let mut sweeps = 0;
    // perf (LEGOPHYS_STICK_SKIP_CERTIFIED=1): an island the exact path certified on the previous solve, with the
    // same body set and row signature, skips the iterative CCP sweeps and goes straight to the exact path.
    let skip_on = exact_on() && exact_this_substep() && crate::env_on("LEGOPHYS_STICK_SKIP_CERTIFIED");
    let keys: Vec<Option<(Vec<usize>, u64)>> = if certify_on() { island_keys(b, contacts).1 } else { Vec::new() };
    let island_key = |r: usize| -> (Vec<usize>, u64) { keys[r].clone().unwrap_or_default() };
    let skip_island: Vec<bool> = if skip_on {
        CERTIFIED.with(|m| {
            let m = m.borrow();
            (0..nb).map(|r| !fixed[r] && root[r] == r && !excluded_root[r] && m.get(&island_key(r).0).is_some_and(|s| *s == island_key(r).1)).collect()
        })
    } else {
        Vec::new()
    };
    let skip_row = |c: &Contact| -> bool {
        if skip_island.is_empty() {
            return false;
        }
        let owner = if !fixed[c.pair[0]] { c.pair[0] } else { c.pair[1] };
        !fixed[owner] && skip_island[root[owner]]
    };
    // Per island: is the current CCP iterate also a Coulomb solution?
    let check = |b: &[Body], contacts: &[Contact]| -> (Vec<bool>, Vec<bool>, f64) {
        // "Loaded" = normal impulse above 1e-9 of the largest in this solve: interior-point duals
        // are strictly positive on separating rows, and a 1e-9 relative impulse carries
        // negligible power (it cannot hold or move anything at the 1e-4 mm/s tolerance).
        let lmax = contacts.iter().zip(&rows).map(|(c, (bs, _))| bs[0].dot(&c.impulse)).fold(0f64, f64::max);
        let lmin = 1e-9 * lmax;
        let mut bad = vec![false; nb];
        let mut has_row = vec![false; nb];
        let mut worst_slip = 0f64;
        for (c, (bs, _)) in contacts.iter().zip(&rows) {
            let [a, d] = c.pair;
            let owner = if !fixed[a] { a } else { d };
            if fixed[owner] {
                continue;
            }
            let r = root[owner];
            has_row[r] = true;
            let x = b[d].speed(c.arms[1]) - b[a].speed(c.arms[0]);
            let v = V::new(bs[0].dot(&x), bs[1].dot(&x), bs[2].dot(&x));
            let ln = bs[0].dot(&c.impulse);
            let ln = if ln > lmin { ln } else { 0. };
            let penetrates = v.x + c.bias.max(0.) < -TOL;
            // loaded touching row: stick (tangent) and complementarity (normal)
            let slides = ln > 0. && c.bias <= 0. && ((v.y * v.y + v.z * v.z).sqrt() > TOL || v.x > TOL);
            // a loaded speculative row must close exactly to its allowance
            let slides = slides || (ln > 0. && c.bias > 0. && (v.x + c.bias).abs() > TOL);
            if ln > 0. && c.bias <= 0. {
                worst_slip = worst_slip.max((v.y * v.y + v.z * v.z).sqrt()).max(v.x.abs());
            }
            if penetrates || slides {
                bad[r] = true;
            }
        }
        (bad, has_row, worst_slip)
    };
    // Rolling rows change the start of the exact solve during the sweeps; then the filter has to wait for their end.
    let ask_filter = stick_filter::on() && exact_on() && exact_this_substep() && !with_extra && !certify_on() && !collapse_on() && !diag && !stage_on;
    let held = |r: usize, pieces: usize| HELD.with(|h| h.borrow().contains(&(r, pieces)));
    for _ in 0..limit {
        sweeps += 1;
        if with_extra {
            // rolling rows re-read the CCP loads, as in a PGS sweep
            extra(b, contacts);
        }
        let mut worst = 0f64;
        for (c, (bs, step)) in contacts.iter_mut().zip(&rows) {
            if *step == 0. || skip_row(c) {
                continue;
            }
            let [a, d] = c.pair;
            let v = b[d].speed(c.arms[1]) - b[a].speed(c.arms[0]);
            let mut g = local(c, bs, v);
            g.x += c.bias;
            let l0 = local(c, bs, c.impulse);
            let x = l0 - g * *step;
            let l1 = if c.bias > 0. {
                V::new(x.x.max(0.), 0., 0.)
            } else {
                let mu = c.friction;
                let tn = (x.y * x.y + x.z * x.z).sqrt();
                if tn <= mu * x.x {
                    x
                } else if mu * tn <= -x.x {
                    V::zeros()
                } else {
                    let s = (x.x + mu * tn) / (1. + mu * mu);
                    V::new(s, mu * s * x.y / tn, mu * s * x.z / tn)
                }
            };
            let dl = l1 - l0;
            if dl == V::zeros() {
                continue;
            }
            let delta = bs[0] * dl.x + bs[1] * dl.y + bs[2] * dl.z;
            if !fixed[a] {
                b[a].apply(c.arms[0], -delta);
            }
            if !fixed[d] {
                b[d].apply(c.arms[1], delta);
            }
            c.impulse += delta;
            worst = worst.max(delta.norm_squared());
        }
        if nncg {
            // NNCG momentum (Silcowitz); same shape as perf's nncg_momentum.
            let rn: f64 = contacts.iter().zip(&lam0).map(|(c, l)| (c.impulse - l).norm_squared()).sum();
            if sweeps > 1 && rprev > 0. {
                let beta = rn / rprev;
                if beta > 1. {
                    p.iter_mut().for_each(|x| *x = V::zeros());
                } else {
                    for (ci, c) in contacts.iter_mut().enumerate() {
                        if rows[ci].1 == 0. || skip_row(c) {
                            continue;
                        }
                        let r = c.impulse - lam0[ci];
                        let next = cone(c, &rows[ci].0, c.impulse + p[ci] * beta);
                        let delta = next - c.impulse;
                        let [a, d] = c.pair;
                        if !fixed[a] {
                            b[a].apply(c.arms[0], -delta);
                        }
                        if !fixed[d] {
                            b[d].apply(c.arms[1], delta);
                        }
                        c.impulse = next;
                        p[ci] = p[ci] * beta + r;
                    }
                }
            } else {
                for (ci, c) in contacts.iter().enumerate() {
                    p[ci] = c.impulse - lam0[ci];
                }
            }
            rprev = rn;
            for (l, c) in lam0.iter_mut().zip(contacts.iter()) {
                *l = c.impulse;
            }
        }
        if worst <= 1e-18 {
            break;
        }
        // Early exit: every island already satisfies the Coulomb-stick check.
        if sweeps % 8 == 0 {
            let open = check(b, contacts).0;
            if !open.iter().enumerate().any(|(r, x)| *x && !skip_island.get(r).copied().unwrap_or(false)) {
                break;
            }
            // LEGOPHYS_STICK_FILTER: where every island certainly slides in the exact solution, nothing below can be
            // accepted, so this is where it ends: all keep their PGS result.
            if sweeps == 8 && ask_filter {
                let kept = (0..nb).all(|r| {
                    let has = |c: &Contact| {
                        let owner = if !fixed[c.pair[0]] { c.pair[0] } else { c.pair[1] };
                        !fixed[owner] && root[owner] == r
                    };
                    if fixed[r] || root[r] != r || excluded_root[r] || !contacts.iter().any(has) {
                        return true;
                    }
                    let island: Vec<usize> = (0..nb).filter(|&i| !fixed[i] && root[i] == r).collect();
                    let irows: Vec<(usize, [V; 3])> = (0..contacts.len()).filter(|&ci| has(&contacts[ci]) && rows[ci].1 != 0.).map(|ci| (ci, rows[ci].0)).collect();
                    open[r] && !held(r, island.len()) && crate::stick_exact::certainly_slides(b, contacts, &island, &irows)
                });
                if kept {
                    for (x, (v, w)) in b.iter_mut().zip(&saved_b).enumerate().filter(|(i, _)| !fixed[*i]).map(|(_, x)| x) {
                        x.velocity = *v;
                        x.spin = *w;
                    }
                    contacts.iter_mut().zip(&saved_c).for_each(|(c, x)| c.impulse = *x);
                    return;
                }
            }
        }
    }
    stg[0] = stage_t0.elapsed().as_secs_f64();
    let (bad, has_row, worst_slip) = check(b, contacts);
    // Skipped (previously certified) islands always take the exact path; excluded islands never.
    let bad: Vec<bool> = bad.iter().enumerate().map(|(r, x)| *x || skip_island.get(r).copied().unwrap_or(false) || excluded_root[r]).collect();
    let exact_ran: Vec<bool> = if exact_on() && exact_this_substep() {
        (0..nb).map(|r| bad[r] && has_row[r] && !fixed[r] && root[r] == r && !excluded_root[r]).collect()
    } else {
        vec![false; nb]
    };
    // Exact path: islands the iterative CCP could not certify get the interior-point CCP.
    let mut exact_n = (0usize, 0usize, 0f64, 0u32);
    let desaxce: usize = std::env::var("LEGOPHYS_STICK_DESAXCE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    // fixed-point residual on mu*|v_t| (mm/s): the stick tolerance scaled by mu
    const DS_TOL: f64 = 0.5 * TOL;
    let mut ds_stats = (0usize, 0usize, 0usize);
    let mut ds_ok = vec![false; nb];
    let mut frac_log: Vec<(usize, f64, usize)> = Vec::new();
    let mut dyn_skipped = 0usize;
    // LEGOPHYS_STICK_DS_THETA: damped fixed-point update off += theta*(new - off) (default 1)
    let ds_theta: f64 = std::env::var("LEGOPHYS_STICK_DS_THETA").ok().and_then(|s| s.parse().ok()).unwrap_or(1.);
    let ds_trace = std::env::var_os("LEGOPHYS_DIAG_DSITER").is_some();
    let (bad, has_row, worst_slip) = if exact_on() && exact_this_substep() && bad.iter().any(|x| *x) {
        for r in 0..nb {
            if fixed[r] || root[r] != r || !bad[r] || !has_row[r] || excluded_root[r] {
                continue;
            }
            let island: Vec<usize> = (0..nb).filter(|&i| !fixed[i] && root[i] == r).collect();
            let irows: Vec<(usize, [V; 3])> = contacts
                .iter()
                .enumerate()
                .filter(|(ci, c)| {
                    let [a, d] = c.pair;
                    let owner = if !fixed[a] { a } else { d };
                    !fixed[owner] && root[owner] == r && rows[*ci].1 != 0.
                })
                .map(|(ci, _)| (ci, rows[ci].0))
                .collect();
            // perf R1 frozen rows, computed from the PGS state before any exact solve (see the de Saxce block).
            let r1 = crate::env_on("LEGOPHYS_STICK_R1");
            let vth: f64 = std::env::var("LEGOPHYS_STICK_R1_VTH").ok().and_then(|s| s.parse().ok()).unwrap_or(9810. * 0.0005);
            let (frozen_early, n_loaded): (Vec<bool>, usize) = if r1 {
                let lmax_pgs = irows.iter().map(|&(ci, bs)| bs[0].dot(&saved_c[ci])).fold(0f64, f64::max);
                let mut nl = 0;
                let f = irows.iter().map(|&(ci, bs)| {
                    let c = &contacts[ci];
                    let loaded = bs[0].dot(&saved_c[ci]) > 1e-9 * lmax_pgs;
                    if !loaded {
                        return false;
                    }
                    nl += 1;
                    if c.bias > 0. {
                        return true;
                    }
                    let sp = |i: usize, r: V| saved_b[i].0 + saved_b[i].1.cross(&r);
                    let va = if fixed[c.pair[0]] { b[c.pair[0]].speed(c.arms[0]) } else { sp(c.pair[0], c.arms[0]) };
                    let vd = if fixed[c.pair[1]] { b[c.pair[1]].speed(c.arms[1]) } else { sp(c.pair[1], c.arms[1]) };
                    (vd - va).norm() > vth
                }).collect();
                (f, nl)
            } else {
                (vec![false; irows.len()], 0)
            };
            let frozen_frac = frozen_early.iter().filter(|x| **x).count() as f64 / n_loaded.max(1) as f64;
            frac_log.push((r, frozen_frac, island.len()));
            // perf dynamic-island rule (LEGOPHYS_STICK_DYN_FRAC=x): frozen fraction of loaded rows above x -> no exact
            // solve and no de Saxce; the island keeps the iterative/PGS result this substep.
            if let Some(x) = std::env::var("LEGOPHYS_STICK_DYN_FRAC").ok().and_then(|s| s.parse::<f64>().ok()) {
                if frozen_frac > x {
                    stg[7] += 0.;
                    dyn_skipped += 1;
                    continue;
                }
            }
            let st = {
                // perf fast path (LEGOPHYS_STICK_ACTIVE=1): active-set equality solve, interior point on failure.
                let fast = if crate::env_on("LEGOPHYS_STICK_ACTIVE") {
                    let s = crate::stick_exact::solve_island_active(b, contacts, &island, &irows, TOL);
                    if diag {
                        eprintln!("STICKACTIVE ok {} rounds {} ms {:.3}", s.ok, s.iterations, s.seconds * 1e3);
                    }
                    s.ok.then_some(s)
                } else {
                    None
                };
                match fast {
                    Some(s) => s,
                    None => crate::stick_exact::solve_island(b, contacts, &island, &irows, &[], !held(r, island.len())),
                }
            };
            exact_n.0 += 1;
            exact_n.1 += st.ok as usize;
            exact_n.2 += st.seconds;
            stg[1] += st.seconds;
            stg[3] += 1.;
            exact_n.3 = exact_n.3.max(st.iterations);
            // de Saxce fixed point (LEGOPHYS_STICK_DESAXCE=N): offset each row's normal
            // velocity by mu*|v_t| of the previous iterate; the fixed point is an exact
            // Coulomb solution including sliding (no Anitescu normal lift).
            if desaxce > 0 && st.ok {
                let slip_vel = |x: V, bs: &[V; 3], c: &Contact| -> f64 {
                    if c.bias > 0. { 0. } else { c.friction * (bs[1].dot(&x).powi(2) + bs[2].dot(&x).powi(2)).sqrt() }
                };
                let slip_of = |b: &[Body], contacts: &[Contact]| -> Vec<f64> {
                    irows.iter().map(|&(ci, bs)| {
                        let c = &contacts[ci];
                        slip_vel(b[c.pair[1]].speed(c.arms[1]) - b[c.pair[0]].speed(c.arms[0]), &bs, c)
                    }).collect()
                };
                let ke = |b: &[Body]| -> f64 {
                    island.iter().map(|&i| {
                        let inertia: M = b[i].inverse_inertia.try_inverse().unwrap_or(M::zeros());
                        0.5 * b[i].velocity.norm_squared() / b[i].inverse_mass + 0.5 * b[i].spin.dot(&(inertia * b[i].spin))
                    }).sum()
                };
                let k_pgs: f64 = island.iter().map(|&i| {
                    let inertia: M = b[i].inverse_inertia.try_inverse().unwrap_or(M::zeros());
                    0.5 * saved_b[i].0.norm_squared() / b[i].inverse_mass + 0.5 * saved_b[i].1.dot(&(inertia * saved_b[i].1))
                }).sum();
                // CCP state S0 (each start re-solves from the same v0; only offsets differ)
                let snap = |b: &[Body], contacts: &[Contact]| -> (Vec<(V, V)>, Vec<V>) {
                    (island.iter().map(|&i| (b[i].velocity, b[i].spin)).collect(), irows.iter().map(|&(ci, _)| contacts[ci].impulse).collect())
                };
                let restore = |b: &mut [Body], contacts: &mut [Contact], s: &(Vec<(V, V)>, Vec<V>)| {
                    for (k, &i) in island.iter().enumerate() {
                        b[i].velocity = s.0[k].0;
                        b[i].spin = s.0[k].1;
                    }
                    for (k, &(ci, _)) in irows.iter().enumerate() {
                        contacts[ci].impulse = s.1[k];
                    }
                };
                let s0 = snap(b, contacts);
                let ccp_slip = slip_of(b, contacts);
                // starts: a = CCP slip; b = PGS slip; c = CCP slip only on rows of bodies with a slipping loaded row
                let pgs_slip: Vec<f64> = irows.iter().map(|&(ci, bs)| {
                    let c = &contacts[ci];
                    let sp = |i: usize, r: V| saved_b[i].0 + saved_b[i].1.cross(&r);
                    let va = if fixed[c.pair[0]] { b[c.pair[0]].speed(c.arms[0]) } else { sp(c.pair[0], c.arms[0]) };
                    let vd = if fixed[c.pair[1]] { b[c.pair[1]].speed(c.arms[1]) } else { sp(c.pair[1], c.arms[1]) };
                    slip_vel(vd - va, &bs, c)
                }).collect();
                let mut moving = vec![false; nb];
                for (k, &(ci, _)) in irows.iter().enumerate() {
                    if ccp_slip[k] > DS_TOL {
                        let c = &contacts[ci];
                        moving[c.pair[0]] = true;
                        moving[c.pair[1]] = true;
                    }
                }
                let only_moving: Vec<f64> = irows.iter().enumerate().map(|(k, &(ci, _))| {
                    let c = &contacts[ci];
                    let both_moving = (fixed[c.pair[0]] || moving[c.pair[0]]) && (fixed[c.pair[1]] || moving[c.pair[1]]);
                    if both_moving { ccp_slip[k] } else { 0. }
                }).collect();
                let starts_env = std::env::var("LEGOPHYS_STICK_DS_STARTS").unwrap_or_else(|_| "a".into());
                // The CCP minimises KE over the whole cone, so it bounds every Coulomb solution
                // from below; if it is itself slip-free it IS the maximally dissipative Coulomb
                // solution and no other start can beat it.
                let starts_env = if ccp_slip.iter().all(|x| *x <= DS_TOL) { "a".to_string() } else { starts_env };
                // perf R1 (LEGOPHYS_STICK_R1=1, B's per-row form): a loaded row whose PGS relative velocity exceeds
                // g*h (a resting contact cannot build more than one substep of gravity; above it the row is in an
                // impact/sliding regime), or a loaded speculative row, keeps its de Saxce offset frozen at the
                // CCP-slip start value; only the resting rows iterate and set convergence; one start ('a').
                // Frozen rows still face the sliding-admitting acceptance check below.
                let frozen: Vec<bool> = frozen_early.clone();
                let any_frozen = frozen.iter().any(|x| *x);
                if any_frozen {
                    stg[6] += 1.;
                }
                let starts_env = if any_frozen { "a".to_string() } else { starts_env };
                // perf R2 (LEGOPHYS_STICK_R2=1): abort a start once the projected iterations to DS_TOL at the observed
                // contraction exceed the remaining budget (or it stops contracting); abort = not converged.
                let r2 = crate::env_on("LEGOPHYS_STICK_R2");
                let mut best: Option<(f64, (Vec<(V, V)>, Vec<V>), char)> = None;
                let mut conv_kes: Vec<(char, f64)> = vec![];
                let mut it_max = 0;
                let mut last_off: Vec<f64> = vec![];
                for start in starts_env.chars() {
                    let init = match start { 'b' => pgs_slip.clone(), 'c' => only_moving.clone(), _ => ccp_slip.clone() };
                    restore(b, contacts, &s0);
                    let mut off = init;
                    // stick start: converged if the CCP state already has no slip and offsets are zero
                    let mut converged = start == 'a' && off.iter().all(|x| *x <= DS_TOL);
                    if !converged {
                        stg[5] += 1.;
                    }
                    let mut it = 0;
                    let mut res_prev = f64::INFINITY;
                    while !converged && it < desaxce {
                        it += 1;
                        let st2 = crate::stick_exact::solve_island(b, contacts, &island, &irows, &off, true);
                        exact_n.2 += st2.seconds;
                        stg[2] += st2.seconds;
                        stg[4] += 1.;
                        if !st2.ok {
                            break;
                        }
                        let next = slip_of(b, contacts);
                        let res = next.iter().zip(&off).zip(&frozen).filter(|(_, f)| !**f).map(|((x, y), _)| (x - y).abs()).fold(0f64, f64::max);
                        if ds_trace {
                            let worst = next.iter().zip(&off).enumerate().max_by(|x, y| (x.1 .0 - x.1 .1).abs().total_cmp(&(y.1 .0 - y.1 .1).abs())).map(|(k, (x, y))| (contacts[irows[k].0].pair, *x, *y));
                            eprintln!("DSITER start {start} it {it} res {res:.3e} worst {:?}", worst);
                        }
                        off = off.iter().zip(&next).zip(&frozen).map(|((o, n), f)| if *f { *o } else { o + ds_theta * (n - o) }).collect();
                        converged = res <= DS_TOL;
                        if r2 && !converged && it >= 2 {
                            let rate = res / res_prev;
                            let needed = if rate < 1. && rate > 0. { (DS_TOL / res).ln() / rate.ln() } else { f64::INFINITY };
                            if it as f64 + needed > desaxce as f64 {
                                stg[7] += 1.;
                                break;
                            }
                        }
                        res_prev = res;
                    }
                    it_max = it_max.max(it);
                    last_off = off.clone();
                    if converged {
                        let k = ke(b);
                        conv_kes.push((start, k));
                        if best.as_ref().map_or(true, |x| k < x.0) {
                            best = Some((k, snap(b, contacts), start));
                        }
                    }
                }
                ds_stats.0 += 1;
                ds_stats.1 += best.is_some() as usize;
                ds_stats.2 = ds_stats.2.max(it_max);
                if starts_env.len() > 1 && ds_trace {
                    eprintln!("DSSTARTS {:?} best {:?}", conv_kes, best.as_ref().map(|x| x.2));
                }
                match best {
                    Some((k_ds, s, _)) => {
                        restore(b, contacts, &s);
                        // perf/B: frozen-row consistency (LEGOPHYS_STICK_FROZEN_LOG=1): a frozen row whose final slip
                        // (the offset it would iterate to) differs from its frozen offset by > DS_TOL is not at a
                        // Coulomb fixed point. LEGOPHYS_STICK_FROZEN_REJECT=1 rejects such islands.
                        if any_frozen {
                            let fin = slip_of(b, contacts);
                            let mut n_bad = 0;
                            for k in 0..frozen.len() {
                                let d = (fin[k] - last_off[k]).abs();
                                if frozen[k] && d > DS_TOL {
                                    n_bad += 1;
                                    if std::env::var_os("LEGOPHYS_STICK_FROZEN_LOG").is_some() {
                                        eprintln!("FROZENBAD pair {:?} off {:.3e} final {:.3e} d {:.3e}", contacts[irows[k].0].pair, last_off[k], fin[k], d);
                                    }
                                }
                            }
                            if n_bad > 0 && crate::env_on("LEGOPHYS_STICK_FROZEN_REJECT") {
                                restore(b, contacts, &s0);
                                continue;
                            }
                        }
                        // maximal dissipation also against PGS's own (approximate) solution
                        if k_ds <= k_pgs * (1. + 1e-9) + 1e-300 || crate::env_on("LEGOPHYS_STICK_DS_NOKE") {
                            ds_ok[r] = true;
                        } else if ds_trace {
                            eprintln!("DSKE reject island {} KE ds {:.4e} > pgs {:.4e}", island.len(), k_ds, k_pgs);
                        }
                    }
                    None => restore(b, contacts, &s0),
                }
            }
        }
        // perf collapse: a collapsed island (certified stick last tick, advanced once per tick) is accepted only if it
        // still sticks; no de Saxce sliding acceptance at s = 0 (B: the full-tick PGS KE is a looser reference).
        // Any slide -> rejected -> pile.rs undoes and re-substeps it.
        COLLAPSED_NOW.with(|cn| {
            let cn = cn.borrow();
            if !cn.is_empty() {
                for i in 0..nb.min(cn.len()) {
                    if cn[i] && !fixed[i] {
                        ds_ok[root[i]] = false;
                    }
                }
            }
        });
        let (mut bad2, h2, w2) = check(b, contacts);
        // de Saxce-converged islands: Coulomb check that also admits exact sliding rows
        // (|v_n| <= TOL, |lam_t| = mu lam_n, lam_t opposite to v_t).
        if ds_ok.iter().any(|x| *x) && std::env::var_os("LEGOPHYS_STICK_DS_STICKONLY").is_none() {
            let lmax = contacts.iter().zip(&rows).map(|(c, (bs, _))| bs[0].dot(&c.impulse)).fold(0f64, f64::max);
            for r in 0..nb {
                if ds_ok[r] {
                    bad2[r] = false;
                }
            }
            for (c, (bs, _)) in contacts.iter().zip(&rows) {
                let [a, d] = c.pair;
                let owner = if !fixed[a] { a } else { d };
                if fixed[owner] || !ds_ok[root[owner]] {
                    continue;
                }
                let x = b[d].speed(c.arms[1]) - b[a].speed(c.arms[0]);
                let v = V::new(bs[0].dot(&x), bs[1].dot(&x), bs[2].dot(&x));
                let ln = bs[0].dot(&c.impulse);
                let lt = c.impulse - bs[0] * ln;
                let vt = x - bs[0] * v.x;
                let penetrates = v.x + c.bias.max(0.) < -TOL;
                let loaded = ln > 1e-9 * lmax;
                let bad_row = if !loaded {
                    false
                } else if c.bias > 0. {
                    (v.x + c.bias).abs() > TOL
                } else if v.x.abs() > TOL {
                    true
                } else if vt.norm() <= TOL {
                    false
                } else {
                    // sliding: on the cone boundary and opposing the slip
                    lt.norm() < c.friction * ln * (1. - 1e-6) || lt.dot(&vt) > -0.999 * lt.norm() * vt.norm()
                };
                if penetrates || bad_row {
                    bad2[root[owner]] = true;
                } else if ds_trace && loaded && vt.norm() > TOL && c.bias <= 0. {
                    eprintln!("DSSLIDE pair {:?} vt {:.3e} ln {:.3e} vn {:.2e}", c.pair, vt.norm(), ln, v.x);
                }
            }
        }
        if diag && ds_stats.0 > 0 {
            eprintln!("STICKDESAXCE islands {} converged {} max_it {}", ds_stats.0, ds_stats.1, ds_stats.2);
        }
        for r in 0..nb {
            if excluded_root[r] {
                bad2[r] = true;
            }
        }
        (bad2, h2, w2)
    } else {
        (bad, has_row, worst_slip)
    };
    if diag && exact_n.0 > 0 {
        let lmax = contacts.iter().zip(&rows).map(|(c, (bs, _))| bs[0].dot(&c.impulse)).fold(0f64, f64::max);
        let mut slips: Vec<(f64, [usize; 2], f64, f64)> = contacts.iter().zip(&rows).filter_map(|(c, (bs, _))| {
            let [a, d] = c.pair;
            let owner = if !fixed[a] { a } else { d };
            if fixed[owner] || !bad[root[owner]] { return None; }
            let x = b[d].speed(c.arms[1]) - b[a].speed(c.arms[0]);
            let ln = bs[0].dot(&c.impulse);
            if ln <= 1e-9 * lmax { return None; }
            let lt = (c.impulse - bs[0] * ln).norm();
            Some(((bs[1].dot(&x).powi(2) + bs[2].dot(&x).powi(2)).sqrt().max(bs[0].dot(&x).abs()), c.pair, ln / lmax, lt / (c.friction * ln)))
        }).collect();
        slips.sort_by(|x, y| y.0.total_cmp(&x.0));
        let nslip = slips.iter().filter(|s| s.0 > 1e-4).count();
        eprintln!("STICKREJ slipping_loaded {} top {:?}", nslip, slips.iter().take(4).map(|s| (s.1, format!("{:.2e}", s.0), format!("{:.1e}", s.2), format!("{:.2}", s.3))).collect::<Vec<_>>());
        eprintln!("STICKEXACT islands {} solved {} total_ms {:.2} max_iter {}", exact_n.0, exact_n.1, exact_n.2 * 1e3, exact_n.3);
    }
    let (mut accepted, mut rejected) = (0usize, 0usize);
    if stick_filter::on() {
        HELD.with(|h| {
            let mut h = h.borrow_mut();
            for r in (0..nb).filter(|&r| exact_ran[r]) {
                h.retain(|x| x.0 != r);
                if !bad[r] {
                    h.insert((r, (0..nb).filter(|&i| !fixed[i] && root[i] == r).count()));
                }
            }
        });
    }
    if certify_on() && exact_ran.iter().any(|x| *x) {
        CERTIFIED.with(|m| {
            let mut m = m.borrow_mut();
            for r in 0..nb {
                if exact_ran[r] {
                    let (k, s) = island_key(r);
                    if bad[r] { m.remove(&k); } else { m.insert(k, s); }
                }
            }
        });
    }
    for i in 0..nb {
        if !fixed[i] && root[i] == i && has_row[i] {
            if bad[i] { rejected += 1 } else { accepted += 1 }
        }
    }
    for i in 0..nb {
        if !fixed[i] && bad[root[i]] {
            b[i].velocity = saved_b[i].0;
            b[i].spin = saved_b[i].1;
        }
    }
    if collapse_on() {
        STICK_REJECTED.with(|r| *r.borrow_mut() = (0..nb).map(|i| !fixed[i] && bad[root[i]]).collect());
    }
    if stage_on {
        for (r, f, n) in &frac_log {
            eprintln!("ISLFROZEN frac {:.4} n {} accepted {}", f, n, !bad[*r]);
        }
        eprintln!("STICKSTAGE total_ms {:.3} ccp_ms {:.3} exact_ms {:.3} ds_ms {:.3} n_exact {} n_ds {} n_starts {} islands {} accepted {} rejected {} rows {} frozen_islands {} r2_aborts {} dyn_skipped {}",
            stage_t0.elapsed().as_secs_f64() * 1e3, stg[0] * 1e3, stg[1] * 1e3, stg[2] * 1e3, stg[3], stg[4], stg[5],
            accepted + rejected, accepted, rejected, contacts.len(), stg[6], stg[7], dyn_skipped);
    }
    let keep_pgs = crate::env_on("LEGOPHYS_STICK_KEEP_PGS_IMPULSE");
    for (ci, c) in contacts.iter_mut().enumerate() {
        let [a, d] = c.pair;
        let owner = if !fixed[a] { a } else { d };
        if !fixed[owner] && !bad[root[owner]] && c.impulse != saved_c[ci] {
            // accepted stick island: ledger sees the stick impulses, PGS keeps its warm start
            c.warm = Some(saved_c[ci]);
        }
        if fixed[owner] || bad[root[owner]] || keep_pgs {
            c.impulse = saved_c[ci];
        }
    }
    if diag {
        let mut size = vec![0usize; nb];
        for i in 0..nb {
            if !fixed[i] {
                size[root[i]] += 1;
            }
        }
        let mut sizes: Vec<(usize, bool)> = (0..nb).filter(|&i| !fixed[i] && root[i] == i && has_row[i]).map(|i| (size[i], bad[i])).collect();
        sizes.sort();
        eprintln!("STICKISL {:?}", sizes.iter().map(|(s, b)| if *b { -(*s as i64) } else { *s as i64 }).collect::<Vec<_>>());
        eprintln!("STICKFIRST rows {} sweeps {} islands accepted {} rejected {} worst_slip {:.3e}", contacts.len(), sweeps, accepted, rejected, worst_slip);
    }
}

fn solve_with(
    b: &mut [Body],
    contacts: &mut [Contact],
    limit: usize,
    tolerance: f64,
    warm_start: bool,
    extra: impl FnMut(&mut [Body], &[Contact]) -> f64,
) -> f64 {
    solve_around(b, contacts, limit, tolerance, warm_start, extra, None)
}

/// `solve_with`, with repeated sweeps around the arm (fast_rows.rs) if `local` is given.
fn solve_around(
    b: &mut [Body],
    contacts: &mut [Contact],
    limit: usize,
    tolerance: f64,
    warm_start: bool,
    mut extra: impl FnMut(&mut [Body], &[Contact]) -> f64,
    local: Option<fast_rows::Local>,
) -> f64 {
    #[cfg(all(test, feature="python"))]
    stage::record(stage::Event::SolveBegin{limit,tolerance,warm_start,contacts:contacts.len()},||(&*b,stage::ContactView(contacts)));
    let mut factors = Vec::with_capacity(contacts.len());
    for c in contacts.iter_mut() {
        // PGS warm-starts from its own last impulses, not from a stick split.
        if let Some(w) = c.warm.take() {
            c.impulse = w;
        }
    }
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
    // Rounds around the arm exist only in the fast form.
    let fast = warm_start && (fast_rows::on() || local.is_some());
    if fast {
        (residual, sweeps_run) = fast_rows::sweeps(b, contacts, &factors, limit, tolerance, &mut extra, local);
    }
    for _ in 0..if fast { 0 } else { limit } {
        sweeps_run += 1;
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepBegin,||());
        if skip_rows {
            before.clear();
            before.extend(b.iter().map(|x| (x.velocity, x.spin)));
        }
        // extra() sees the contacts as they stand at the start of the sweep
        // (the live rolling bound reads its loads here).
        residual = extra(b, contacts);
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
            let tangent = if fast_rows::true_slip() && tangent.norm_squared() > radius * radius {
                // As in fast_rows.rs: one step for both tangents, so that friction ends up against the slip.
                let held = c.impulse - n * old;
                let free = slip - n * n.dot(&slip);
                held - free / (inv[0].max(inv[2]) + t2.dot(&(k * t1)).abs())
            } else {
                tangent
            };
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
            if narrow_profile::pair_rows_on() {
                narrow_profile::pair_row(c.pair, 1);
                if delta != V::zeros() {
                    narrow_profile::pair_row(c.pair, 2);
                }
            }
        }
        if prof {
            narrow_profile::curve(sweeps_run - 1, residual, worst.1);
            worst = (-1., [0, 0]);
        }
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepEnd{max_update_squared:residual},||());
        if residual <= tolerance * tolerance {
            break;
        }
    }
    // Pile solves only (warm-started); the arm-local solve couples joint rows
    // through `extra`, which the CCP pass does not see.
    if stick_first_on() && warm_start && !contacts.is_empty() {
        stick_first(b, contacts, &factors, limit, &mut extra);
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
    let mut c = [Contact { pair: [0, 1], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0., warm: None }];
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
            warm: None,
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
        warm: None,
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
