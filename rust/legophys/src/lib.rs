#[cfg(test)]
mod annular_checks;
pub mod arm;
mod cold_static;
mod sparse;
mod cone;
mod soft;
pub mod collision;
mod face_clip;
mod flat_patch;
mod hull_support;
mod face_normal;
pub(crate) mod seam;
mod guarded;
mod helpers;
mod fast_touch;
mod poly_roots;
#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod impulse_ledger;
pub mod pile;
pub mod settlement;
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

/// The named preset `exact`. Individual variables already set in the environment override it.
pub const PROFILE_EXACT: &[(&str, &str)] = &[("LEGOPHYS_INITIAL_REPAIR", "1")];

/// Every variable that changes results, reported in the effective-config line. docs/legophys.md says what they do.
const CONFIG_KEYS: &[&str] = &[
    "LEGOPHYS_INITIAL_REPAIR", "LEGOPHYS_INITIAL_REPAIR_MIN_UM",
    "LEGOPHYS_SOFT_K", "LEGOPHYS_SOFT_EASE", "LEGOPHYS_SOFT_HAIR", "LEGOPHYS_SOFT_KEEP", "LEGOPHYS_SOFT_DAMP", "LEGOPHYS_SOFT_FIRM_DAMP",
    "LEGOPHYS_SOFT_FIRM", "LEGOPHYS_SOFT_GRIP", "LEGOPHYS_SOFT_TWIST", "LEGOPHYS_SOFT_ROLL", "LEGOPHYS_SOFT_ROLLING", "LEGOPHYS_SOFT_JOINTS",
    "LEGOPHYS_SOFT_SLEEP", "LEGOPHYS_SOFT_CALM", "LEGOPHYS_SOFT_STEPS", "LEGOPHYS_SOFT_SETTLED",
    "LEGOPHYS_CONE_BEGIN", "LEGOPHYS_CONE_LEAST", "LEGOPHYS_CONE_SHRINK", "LEGOPHYS_CONE_SHARE", "LEGOPHYS_CONE_HOLD", "LEGOPHYS_CONE_LOOSE",
    "LEGOPHYS_CONE_MISSED", "LEGOPHYS_CONE_ROUNDS", "LEGOPHYS_CONE_AGREED",
    "LEGOPHYS_CONTACT_BOUND", "LEGOPHYS_CONTACT_SLIDE", "LEGOPHYS_CONTACT_NEAR_FIRST", "LEGOPHYS_CONTACT_THREADS",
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
fn every_preset_key_is_reported() {
    assert!(PROFILE_EXACT.iter().all(|(k, _)| CONFIG_KEYS.contains(k)));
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

/// Deepest overlap of two shapes (depth, normal, point in the first one's frame), searched from nothing with parry and
/// the exact tubes (tube.rs).
#[cfg(test)]
fn deepest_contact_with_annuli(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    first_annuli: &collision::Annuli,
    second_annuli: &collision::Annuli,
    relative: &rapier3d::na::Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    use rapier3d::parry::query::ContactManifold;
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    guarded::manifolds(&hull_support::Dispatcher, &relative.cast(), first.as_ref(), second.as_ref(), 0., &mut manifolds, &mut None);
    tube::repair_invalid(first, second, &relative.cast(), &mut manifolds);
    tube::COLD_QUERY.with(|f| f.set(true));
    tube::refine(first, second, first_annuli, second_annuli, &relative.cast(), 0., &mut manifolds);
    tube::COLD_QUERY.with(|f| f.set(false));
    let mut deepest = 0.;
    let mut result = None;
    for m in manifolds {
        let local = m.subshape_pos1.unwrap_or_default();
        for point in m.points {
            if point.dist < deepest {
                deepest = point.dist;
                result = Some((-f64::from(deepest), (local.rotation * m.local_n1).cast::<f64>().normalize(), (local * point.local_p1).cast::<f64>()));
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

/// The step solves the joints' dry friction together with the contacts; LEGOPHYS_SOFT_JOINTS=0: before them.
pub(crate) fn joints_in_solve() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_SOFT_JOINTS").map_or(true, |v| v != "0"))
}
