//! Opt-in per-thread diagnostic counters, excluded from snapshots and physics.
//! Enable before process start with LEGOPHYS_PROFILE_NARROW=1.
use std::{cell::RefCell, sync::OnceLock, time::Instant};

#[cfg(feature = "python")]
pub(crate) const NAMES: [&str; 6] = [
    "generate_total",
    "prepare_static_polys",
    "prepare_dynamic_polys",
    "sat_pairs",
    "clip_patches",
    "parry_manifolds",
];
#[derive(Clone, Copy, Default)]
pub(crate) struct Stats {
    pub seconds: [f64; 6],
    pub calls: [u64; 6],
    pub static_polys: u64,
    pub dynamic_polys: u64,
    pub dynamic_points: u64,
    pub dynamic_normals: u64,
    pub dynamic_edges: u64,
    pub cache_hits: u64,
    pub cache_builds: u64,
    pub cache_identity_misses: u64,
    pub exact_bounds_tests: u64,
    pub exact_bounds_rejects: u64,
    pub points_for_exact_bounds: u64,
}
thread_local! { static STATS:RefCell<Stats>=RefCell::new(Stats::default()); }
static ENABLED: OnceLock<bool> = OnceLock::new();
pub(crate) fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("LEGOPHYS_PROFILE_NARROW").is_some_and(|s| s == "1"))
}
pub(crate) struct Span {
    stage: usize,
    start: Option<Instant>,
}
impl Span {
    pub fn new(stage: usize) -> Self {
        Self {
            stage,
            start: enabled().then(Instant::now),
        }
    }
}
impl Drop for Span {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let elapsed = start.elapsed().as_secs_f64();
            STATS.with(|cell| {
                let mut s = cell.borrow_mut();
                s.seconds[self.stage] += elapsed;
                s.calls[self.stage] += 1;
            });
        }
    }
}
pub(crate) fn polys(statics: usize, dynamics: usize, points: usize, normals: usize, edges: usize) {
    if enabled() {
        STATS.with(|cell| {
            let mut s = cell.borrow_mut();
            s.static_polys += statics as u64;
            s.dynamic_polys += dynamics as u64;
            s.dynamic_points += points as u64;
            s.dynamic_normals += normals as u64;
            s.dynamic_edges += edges as u64;
        });
    }
}
pub(crate) fn cache(hit: bool, identity_miss: bool) {
    if enabled() {
        STATS.with(|cell| {
            let mut s = cell.borrow_mut();
            if identity_miss {
                s.cache_identity_misses += 1;
            } else if hit {
                s.cache_hits += 1;
            } else {
                s.cache_builds += 1;
            }
        });
    }
}
pub(crate) fn cull(tested: usize, rejected: usize, points: usize) {
    if enabled() {
        STATS.with(|cell| {
            let mut s = cell.borrow_mut();
            s.exact_bounds_tests += tested as u64;
            s.exact_bounds_rejects += rejected as u64;
            s.points_for_exact_bounds += points as u64;
        });
    }
}
#[cfg(feature = "python")]
pub(crate) fn snapshot(reset: bool) -> Stats {
    STATS.with(|cell| {
        let result = *cell.borrow();
        if reset {
            *cell.borrow_mut() = Stats::default();
        }
        result
    })
}
