//! DIAG LEGOPHYS_DIAG_SOLVE_DUMP=folder: write the contact problems the solver gets while the arm touches a piece, and
//! its answers, for studies of the solver outside the engine. One in LEGOPHYS_DIAG_SOLVE_EVERY (default 500) of them.
use crate::{arm::coupled::Robot, Body, Contact};
use serde_json::{json, Value};

fn folder() -> Option<&'static str> {
    static F: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("LEGOPHYS_DIAG_SOLVE_DUMP").ok()).as_deref()
}

/// Whether this problem is one to write: its number.
pub(crate) fn wanted(robot: &Robot, n: usize) -> Option<usize> {
    folder()?;
    let mut touched = vec![false; n];
    robot.mark_dynamic_contacts(&mut touched);
    if !touched.contains(&true) {
        return None;
    }
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let i = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let every = crate::env_flag_usize("LEGOPHYS_DIAG_SOLVE_EVERY").unwrap_or(500).max(1);
    // Runs of 8 in a row, to see the change from substep to substep.
    (i % every < 8).then_some(i)
}

pub(crate) fn state(bodies: &[Body], contacts: &[Contact], robot: &Robot, rolling: Value) -> Value {
    json!({
        "bodies": bodies.iter().map(|b| json!([b.velocity.as_slice(), b.spin.as_slice(), b.inverse_mass, b.inverse_inertia.as_slice()])).collect::<Vec<_>>(),
        "contacts": contacts.iter().map(|c| json!([c.pair, c.arms[0].as_slice(), c.arms[1].as_slice(), c.normal.as_slice(), c.friction,
            c.warm.unwrap_or(c.impulse).as_slice(), c.bias])).collect::<Vec<_>>(),
        "arm": robot.solver_rows(),
        "rolling": rolling,
    })
}

pub(crate) fn write(number: usize, before: Value, after: Value) {
    if let Some(f) = folder() {
        let path = std::path::Path::new(f).join(format!("{number:07}.json"));
        if let Err(e) = std::fs::write(&path, json!({"before": before, "after": after}).to_string()) {
            eprintln!("{path:?}: {e}");
        }
    }
}
