//! Opt-in per-thread diagnostic counters, excluded from snapshots and physics.
//! Enable before process start with LEGOPHYS_PROFILE_NARROW=1.
use std::{cell::RefCell, sync::OnceLock, time::Instant};

#[cfg(feature = "python")]
pub(crate) const NAMES: [&str; STAGES] = [
    "generate_total",
    "prepare_static_polys",
    "prepare_dynamic_polys",
    "sat_pairs",
    "clip_patches",
    "parry_manifolds",
    // Pile step phases (advance_scene, catalog path).
    "step_total",
    "bounds_broadphase",
    "pair_update_with",
    "pair_refresh_deep",
    "pair_tube_refine",
    "pair_support_witness",
    "pair_rows",
    "row_sort",
    "projection",
    "rolling_rows",
    "solve",
    "writeback_integrate",
    // Arm path (pile.rs robot branch).
    "arm_prepare",
    "arm_solve_global",
    "arm_solve_local",
    "arm_integrate",
    "arm_sweep",
    "arm_prep_manifolds",
    "arm_prep_bounds",
    "arm_prep_dynamics",
    "arm_prep_kick",
    // solve_with extra() per sweep (rolling sweep) and the live-bound load
    // publish per sweep: per-SWEEP timers, not row builds.
    "rolling_sweep",
    "rolling_publish",
];
pub(crate) const STAGES: usize = 29;
pub(crate) const ROLLING_SWEEP: usize = 27;
pub(crate) const ROLLING_PUBLISH: usize = 28;
pub(crate) const ARM_PREP_KICK: usize = 26;
pub(crate) const ARM_PREP_MANIFOLDS: usize = 23;
pub(crate) const ARM_PREP_BOUNDS: usize = 24;
pub(crate) const ARM_PREP_DYNAMICS: usize = 25;
pub(crate) const ARM_PREPARE: usize = 18;
pub(crate) const ARM_GLOBAL: usize = 19;
pub(crate) const ARM_LOCAL: usize = 20;
pub(crate) const ARM_INTEGRATE: usize = 21;
pub(crate) const ARM_SWEEP: usize = 22;
pub(crate) const STEP_TOTAL: usize = 6;
pub(crate) const BOUNDS: usize = 7;
pub(crate) const UPDATE_WITH: usize = 8;
pub(crate) const REFRESH_DEEP: usize = 9;
pub(crate) const TUBE_REFINE: usize = 10;
pub(crate) const SUPPORT: usize = 11;
pub(crate) const ROWS: usize = 12;
pub(crate) const ROW_SORT: usize = 13;
pub(crate) const PROJECTION: usize = 14;
pub(crate) const ROLLING: usize = 15;
pub(crate) const SOLVE: usize = 16;
pub(crate) const WRITEBACK: usize = 17;
#[derive(Clone, Copy, Default)]
pub(crate) struct Stats {
    pub seconds: [f64; STAGES],
    pub calls: [u64; STAGES],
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
    pub solver_rows: u64,
    pub candidate_pairs: u64,
    pub sweeps: u64,
    pub islands: u64,
    pub largest_island_rows: u64,
    pub row_updates: u64,
    pub zero_delta_updates: u64,
    pub rows_computed: u64,
    pub roll_rows: u64,
    pub roll_active: u64,
    pub zero_plus_hits: u64,
    /// Rounds around the arm (fast_rows.rs), and calls that ended settled, without progress, and at their number.
    pub rounds: u64,
    pub rounds_ended: [u64; 3],
    /// Ticks done again because the arm reached a group that was left out (pile/sleep.rs).
    pub woken_by_arm: u64,
    /// Direct solves of the arm's group (pile/direct.rs), and those given up for sweeps.
    pub direct: [u64; 2],
}
pub(crate) fn direct(good: bool) {
    if enabled() {
        STATS.with(|cell| cell.borrow_mut().direct[usize::from(!good)] += 1);
    }
}
pub(crate) fn woken() {
    if enabled() {
        STATS.with(|cell| cell.borrow_mut().woken_by_arm += 1);
    }
}
pub(crate) fn rounds(count: usize, end: usize) {
    if enabled() {
        STATS.with(|cell| { let mut c = cell.borrow_mut(); c.rounds += count as u64; c.rounds_ended[end] += 1; });
    }
}
pub(crate) fn roll_counts(rows: u64, active: u64) {
    if enabled() {
        STATS.with(|cell| { let mut c = cell.borrow_mut(); c.roll_rows += rows; c.roll_active += active; });
    }
}
pub(crate) fn add_time(stage: usize, s: f64) {
    if enabled() {
        STATS.with(|cell| { let mut c = cell.borrow_mut(); c.seconds[stage] += s; c.calls[stage] += 1; });
    }
}
pub(crate) fn computed_row() {
    STATS.with(|cell| cell.borrow_mut().rows_computed += 1);
}
pub(crate) fn zero_plus_hit() {
    STATS.with(|cell| cell.borrow_mut().zero_plus_hits += 1);
}
thread_local! {
    /// DIAG LEGOPHYS_DIAG_PAIR_ROWS=1: per body pair (rows per solve summed,
    /// row updates, non-zero updates). Excluded from physics.
    pub(crate) static PAIR_ROWS: RefCell<std::collections::HashMap<[usize; 2], [u64; 3]>> = RefCell::new(Default::default());
}
pub(crate) fn pair_rows_on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| crate::env_on("LEGOPHYS_DIAG_PAIR_ROWS"))
}
pub(crate) fn pair_row(pair: [usize; 2], slot: usize) {
    PAIR_ROWS.with(|m| m.borrow_mut().entry(pair).or_default()[slot] += 1);
}
pub(crate) fn zero_delta(zero: bool) {
    STATS.with(|cell| {
        let mut s = cell.borrow_mut();
        s.row_updates += 1;
        s.zero_delta_updates += zero as u64;
    });
}
thread_local! {
    /// Diagnostic only: per-sweep max squared update of every solve, appended
    /// (solve boundary = sweep index 0), and the pair of the worst row in the
    /// final sweep of each solve.
    pub(crate) static CURVES: RefCell<Vec<(u32, f64, [usize; 2])>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn curve(sweep: usize, residual: f64, worst: [usize; 2]) {
    if enabled() {
        CURVES.with(|c| c.borrow_mut().push((sweep as u32, residual, worst)));
    }
}
#[cfg(feature = "python")]
pub(crate) fn take_curves() -> Vec<(u32, f64, [usize; 2])> {
    CURVES.with(|c| std::mem::take(&mut *c.borrow_mut()))
}
pub(crate) fn sweeps(n: usize) {
    if enabled() {
        STATS.with(|cell| cell.borrow_mut().sweeps += n as u64);
    }
}
pub(crate) fn islands(count: usize, largest_rows: usize) {
    if enabled() {
        STATS.with(|cell| {
            let mut s = cell.borrow_mut();
            s.islands += count as u64;
            s.largest_island_rows += largest_rows as u64;
        });
    }
}
pub(crate) fn counts(rows: usize, pairs: usize) {
    if enabled() {
        STATS.with(|cell| {
            let mut s = cell.borrow_mut();
            s.solver_rows += rows as u64;
            s.candidate_pairs += pairs as u64;
        });
    }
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
