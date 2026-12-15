//! Read-only catalog-solve diagnostics (no physics effect).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
pub static SOLVES: AtomicU64 = AtomicU64::new(0);
pub static SWEEPS: AtomicU64 = AtomicU64::new(0);
pub static AT_CAP: AtomicU64 = AtomicU64::new(0);
pub static SOLVE_NS: AtomicU64 = AtomicU64::new(0);
/// last solve's returned update norm and max normal impulse, as f64 bits
pub static LAST_RESIDUAL: AtomicU64 = AtomicU64::new(0);
pub static LAST_LOAD: AtomicU64 = AtomicU64::new(0);
pub fn note(sweeps: u64, cap: u64, residual: f64, load: f64, ns: u64) {
    SOLVES.fetch_add(1, Relaxed);
    SWEEPS.fetch_add(sweeps, Relaxed);
    if sweeps >= cap { AT_CAP.fetch_add(1, Relaxed); }
    SOLVE_NS.fetch_add(ns, Relaxed);
    LAST_RESIDUAL.store(residual.to_bits(), Relaxed);
    LAST_LOAD.store(load.to_bits(), Relaxed);
}
pub fn snapshot() -> [f64; 6] {
    [SOLVES.load(Relaxed) as f64, SWEEPS.load(Relaxed) as f64, AT_CAP.load(Relaxed) as f64, SOLVE_NS.load(Relaxed) as f64 * 1e-9,
     f64::from_bits(LAST_RESIDUAL.load(Relaxed)), f64::from_bits(LAST_LOAD.load(Relaxed))]
}
