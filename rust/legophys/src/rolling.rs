//! Rolling resistance for catalog contacts (0.6.5). See ROLLING_RESISTANCE_PLAN.md.
//!
//! For each contacting catalog pair, one angular row opposes the relative
//! angular velocity tangential to the contact normal (rolling). Spin about the
//! normal is not resisted. The accumulated angular impulse is bounded by
//! mu_r * P_n, where mu_r is a rolling-resistance length (scene mm) and P_n is
//! the pair's normal impulse carried from the previous step (warm start).
//! The nominal mu_r is UNMEASURED (see NOMINAL_M).
use super::{Body, Contact, V};

/// Nominal rolling-resistance length, in metres: 10 um. UNMEASURED.
/// c_rr ~0.001-0.003 for hard polymer on a hard surface, times a 4-8 mm radius.
pub(crate) const NOMINAL_M: f64 = 1.0e-5;

#[derive(Clone)]
pub(crate) struct Row {
    pair: [usize; 2],
    /// Contact patch (leaf-pair manifold index within the body pair) in live
    /// mode; 0 (one row per body pair, 0.6.5) otherwise.
    patch: u32,
    normal: V,
    bound: f64,
    impulse: V,
    /// Rolling-resistance length mu_r of the pair (live bound = mu * load).
    mu: f64,
}

/// Live rolling bound (default): the bound tracks the pair's CURRENT normal
/// impulse, refreshed after every solver sweep (as the Coulomb cones track
/// lambda_n), and every contacting pair keeps its row even with zero warm
/// load (cold/new rows: s974 u8101 had rolling resistance on 13/300 ticks).
/// LEGOPHYS_ROLLING_LIVE_BOUND=1 opts in to the live bound; the default is
/// the 0.6.5 warm-load bound (live regressed s203_wedge and
/// static_catalog_part_matches_heavy_body; see rc-0614 notes).
pub(crate) fn live() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("LEGOPHYS_ROLLING_LIVE_BOUND").is_some_and(|v| v == "1"))
}

type Key = ([usize; 2], u32);

thread_local! {
    /// Per-row summed normal impulse after the latest sweep (indexed like the
    /// rows from `rows()`), published by solve_with while ACTIVE is set.
    static LOADV: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Contact index -> rolling row index (u32::MAX: none), set by rows().
    static ROW_OF: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    static NROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Patch id per contact row, in contact order (set by the pile step).
    static PATCHES: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// (contact, rolling row) of touching rows, built once per solve in begin().
    static PUBLIST: std::cell::RefCell<Vec<(u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// B's exact same-plane rule (LEGOPHYS_ROLLING_PLANE_MERGE=1): patches of
/// one body pair share a row iff, against the group's seed (seeds in order of
/// descending load): both touching; |n1.(p2-p1)| <= slop and |n2.(p1-p2)| <=
/// slop; 1 - n1.n2 <= (slop/L)^2 / 2 with L = max(tangential separation,
/// e1, e2, 1e-3). p = load-weighted centroid (geometric if unloaded) of the
/// patch's contact points (arms from body A's centre: common origin per
/// pair); e = max point distance from p. Returns (rows, patch row -> row).
fn merge_planes(contacts: &[Contact], rows: &[Row], row_of: &[u32]) -> (Vec<Row>, Vec<u32>) {
    const SLOP: f64 = 0.005;
    let np = rows.len();
    let mut load = vec![0f64; np];
    let mut wsum = vec![V::zeros(); np];
    let mut gsum = vec![V::zeros(); np];
    let mut cnt = vec![0usize; np];
    let mut touching = vec![true; np];
    for (i, c) in contacts.iter().enumerate() {
        let k = row_of[i] as usize;
        let l = c.normal.dot(&c.impulse).max(0.);
        load[k] += l;
        wsum[k] += c.arms[0] * l;
        gsum[k] += c.arms[0];
        cnt[k] += 1;
        if c.bias > 0. {
            touching[k] = false;
        }
    }
    let p: Vec<V> = (0..np).map(|k| if load[k] > 0. { wsum[k] / load[k] } else { gsum[k] / cnt[k].max(1) as f64 }).collect();
    let mut ext = vec![0f64; np];
    for (i, c) in contacts.iter().enumerate() {
        let k = row_of[i] as usize;
        ext[k] = ext[k].max((c.arms[0] - p[k]).norm());
    }
    let ok = |s: usize, k: usize| -> bool {
        if !(touching[s] && touching[k]) {
            return false;
        }
        let (n1, n2) = (rows[s].normal, rows[k].normal);
        let dp = p[k] - p[s];
        if n1.dot(&dp).abs() > SLOP || n2.dot(&-dp).abs() > SLOP {
            return false;
        }
        let nb = (n1 + n2).normalize();
        let d = (dp - nb * nb.dot(&dp)).norm();
        let l = d.max(ext[s]).max(ext[k]).max(1e-3);
        1. - n1.dot(&n2) <= 0.5 * (SLOP / l) * (SLOP / l)
    };
    let mut by_pair: std::collections::BTreeMap<[usize; 2], Vec<usize>> = Default::default();
    for k in 0..np {
        by_pair.entry(rows[k].pair).or_default().push(k);
    }
    let mut map = vec![u32::MAX; np];
    let mut out: Vec<Row> = Vec::new();
    // Deterministic: pairs in key order, patches by descending load (ties by index).
    let mut group_of = vec![usize::MAX; np];
    for (_, mut ks) in by_pair {
        ks.sort_by(|&x, &y| load[y].total_cmp(&load[x]).then(x.cmp(&y)));
        let mut seeds: Vec<usize> = Vec::new();
        for &k in &ks {
            if let Some(&s) = seeds.iter().find(|&&s| ok(s, k)) {
                group_of[k] = group_of[s];
            } else {
                seeds.push(k);
                group_of[k] = out.len();
                let mut r = rows[k].clone();
                r.bound = 0.;
                out.push(r);
            }
        }
    }
    // Bounds summed in contact order (as the live publish does).
    for k in 0..np {
        map[k] = group_of[k] as u32;
    }
    for (i, c) in contacts.iter().enumerate() {
        let g = map[row_of[i] as usize] as usize;
        out[g].bound += c.normal.dot(&c.impulse).max(0.) * out[g].mu;
    }
    (out, map)
}

fn plane_merge() -> bool {
    crate::env_flag!("LEGOPHYS_ROLLING_PLANE_MERGE")
}
fn diag_bound() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::env_on("LEGOPHYS_DIAG_ROLL_BOUND"))
}

/// Patch ids (manifold index within the body pair) for the step's contact
/// rows, in contact order: rows are per contact PATCH, not per body pair (a
/// table and a static rim wall are both body 0; a brick can sit on a stud top
/// and touch a tube side of the same neighbour). Rows beyond the list
/// (substep-added speculative rows) get patch u32::MAX.
pub(crate) fn set_patches(ids: impl Iterator<Item = u32>) {
    PATCHES.with(|p| {
        let mut p = p.borrow_mut();
        p.clear();
        p.extend(ids);
    });
}

fn patch_of(i: usize) -> u32 {
    if !live() {
        return 0;
    }
    PATCHES.with(|p| p.borrow().get(i).copied().unwrap_or(u32::MAX))
}

/// Called by rolling::sweep at the start of each live-bound sweep; a no-op
/// unless a live rolling solve is running.
pub(crate) fn publish_loads(contacts: &[Contact], _b: &[Body]) {
    if !ACTIVE.with(|a| a.get()) {
        return;
    }
    // Exact fast form: (contact, row) pairs of touching rows are fixed for the
    // solve (bias and the row map do not change inside solve_with), so they
    // are listed once in begin(); sums run in the same contact order.
    LOADV.with(|l| {
        let mut l = l.borrow_mut();
        let n = NROWS.with(|n| n.get());
        if l.len() != n {
            l.clear();
            l.resize(n, 0.);
        } else {
            l.iter_mut().for_each(|x| *x = 0.);
        }
        PUBLIST.with(|pl| {
            for &(i, k) in pl.borrow().iter() {
                let c = &contacts[i as usize];
                l[k as usize] += c.normal.dot(&c.impulse).max(0.);
            }
        });
    });
}
fn build_publist(contacts: &[Contact]) {
    PUBLIST.with(|pl| {
        let mut pl = pl.borrow_mut();
        pl.clear();
        ROW_OF.with(|ro| {
            let ro = ro.borrow();
            let n = NROWS.with(|n| n.get());
            for (i, c) in contacts.iter().enumerate() {
                // Touching rows only: a speculative row (bias = gap/h > 0) is
                // not yet in contact and carries no rolling resistance.
                if c.bias > 0. {
                    continue;
                }
                if let Some(&k) = ro.get(i) {
                    if (k as usize) < n {
                        pl.push((i as u32, k));
                    }
                }
            }
        });
    });
}

/// Bracket a solve_with call whose extra() is `sweep`: begin() publishes the
/// warm (start-of-solve) loads for sweep 1, end() clears.
pub(crate) fn begin(contacts: &[Contact], b: &[Body]) {
    if live() {
        ACTIVE.with(|a| a.set(true));
        build_publist(contacts);
        publish_loads(contacts, b);
    }
}
pub(crate) fn end() {
    ACTIVE.with(|a| a.set(false));
    LOADV.with(|l| l.borrow_mut().clear());
}

/// One row per contacting pair, with mu(a, b) in scene units (mm).
pub(crate) fn rows(contacts: &[Contact], mu: impl Fn(usize, usize) -> f64) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    let mut index: std::collections::HashMap<Key, usize> = Default::default();
    let mut row_of: Vec<u32> = Vec::with_capacity(contacts.len());
    for (i, c) in contacts.iter().enumerate() {
        let load = c.normal.dot(&c.impulse).max(0.);
        let m = mu(c.pair[0], c.pair[1]);
        let patch = patch_of(i);
        let k = *index.entry((c.pair, patch)).or_insert_with(|| {
            rows.push(Row {
                pair: c.pair,
                patch,
                normal: c.normal,
                bound: 0.,
                impulse: V::zeros(),
                mu: m,
            });
            rows.len() - 1
        });
        rows[k].bound += load * m;
        row_of.push(k as u32);
    }
    if plane_merge() {
        let (merged, map) = merge_planes(contacts, &rows, &row_of);
        rows = merged;
        for r in row_of.iter_mut() {
            *r = map[*r as usize];
        }
    }
    let keep: Vec<bool> = if live() && !crate::env_on("LEGOPHYS_DIAG_ROLL_WARM_PAIRS") {
        rows.iter().map(|r| r.mu > 0.).collect()
    } else {
        rows.iter().map(|r| r.bound > 0.).collect()
    };
    let mut remap = vec![u32::MAX; rows.len()];
    let mut next = 0u32;
    for (k, &kp) in keep.iter().enumerate() {
        if kp {
            remap[k] = next;
            next += 1;
        }
    }
    let mut k = 0;
    rows.retain(|_| { let r = keep[k]; k += 1; r });
    for r in row_of.iter_mut() {
        *r = remap[*r as usize];
    }
    ROW_OF.with(|ro| *ro.borrow_mut() = row_of);
    NROWS.with(|n| n.set(rows.len()));
    rows
}

/// One projected sweep; returns the largest squared impulse update.
pub(crate) fn debug_rows(rows: &[Row], body: usize) {
    for r in rows.iter().filter(|r| r.pair.contains(&body)) {
        eprintln!("ROLL pair {:?} n {:?} bound {:.4e} impulse {:.4e}", r.pair, r.normal.as_slice(), r.bound, r.impulse.norm());
    }
}

/// Impulses of the rows of bodies marked in `group`, in order.
pub(crate) fn impulses(rows: &[Row], group: &[bool], out: &mut Vec<V>) {
    out.extend(rows.iter().filter(|r| r.pair.iter().any(|&i| group[i])).map(|r| r.impulse));
}

/// Take such impulses over; the speeds are the caller's.
pub(crate) fn take(rows: &mut [Row], group: &[bool], from: &[V]) {
    rows.iter_mut().filter(|r| r.pair.iter().any(|&i| group[i])).zip(from).for_each(|(r, x)| r.impulse = *x);
}

/// Pair, normal, bound and impulse of every row (pile/problem_dump.rs).
pub(crate) fn listed(rows: &[Row]) -> serde_json::Value {
    rows.iter().map(|r| serde_json::json!([r.pair, r.normal.as_slice(), r.bound, r.impulse.as_slice()])).collect()
}

/// Impulse ledger: each row's applied angular impulse for one solve (rows are
/// built cold, so the final impulse is the applied total): +impulse on pair[1],
/// -impulse on pair[0], exactly as sweep_with applies it. (pair, normal, impulse).
pub(crate) fn ledger_couples(rows: &[Row]) -> Vec<([usize; 2], V, V)> {
    rows.iter().map(|r| (r.pair, r.normal, r.impulse)).collect()
}

/// Add one substep's couples to the tick's: the n-th row of a body pair to the n-th of that pair, since which pairs
/// have rows, and in what order, can change between substeps.
pub(crate) fn add_couples(total: &mut Vec<([usize; 2], V, V)>, couples: &[([usize; 2], V, V)]) {
    let mut at: std::collections::HashMap<[usize; 2], Vec<usize>> = Default::default();
    for (i, c) in total.iter().enumerate() {
        at.entry(c.0).or_default().push(i);
    }
    let mut used: std::collections::HashMap<[usize; 2], usize> = Default::default();
    for c in couples {
        let n = used.entry(c.0).or_default();
        match at.get(&c.0).and_then(|rows| rows.get(*n)) {
            Some(&i) => total[i].2 += c.2,
            None => total.push(*c),
        }
        *n += 1;
    }
}

/// One projected sweep; returns the largest squared impulse update.
pub(crate) fn sweep(rows: &mut [Row], b: &mut [Body], contacts: &[Contact]) -> f64 {
    let live_on = live() && ACTIVE.with(|a| a.get());
    if live_on {
        // Loads as they stand at the start of this sweep. Identical to the
        // former publish after the previous sweep (nothing touches the
        // contacts between the end of one sweep and the next sweep's extra());
        // for sweep 1 it equals begin()'s start-of-solve publish.
        publish_loads(contacts, b);
        // Borrow the published loads in place (no per-sweep copy).
        LOADV.with(|l| sweep_with(rows, b, Some(&l.borrow())))
    } else {
        sweep_with(rows, b, None)
    }
}
fn sweep_with(rows: &mut [Row], b: &mut [Body], loads: Option<&[f64]>) -> f64 {
    if loads.is_none() && crate::fast_rows::on() && !diag_bound() {
        return sweep_fast(rows, b);
    }
    let mut residual = 0f64;
    let mut active = 0u64;
    let diag = diag_bound();
    for (ri, r) in rows.iter_mut().enumerate() {
        if let Some(loads) = loads {
            r.bound = r.mu * loads.get(ri).copied().unwrap_or(0.);
        }
        if diag {
            eprintln!("ROLLB {:?}/{} n {:.2?} bound {:.6e} imp {:.6e}", r.pair, r.patch, r.normal.as_slice(), r.bound, r.impulse.norm());
        }
        if r.bound == 0. && r.impulse == V::zeros() {
            // Unloaded patch with no impulse: the projected update is zero.
            continue;
        }
        let [a, d] = r.pair;
        let n = r.normal;
        let w = b[d].spin - b[a].spin;
        let wt = w - n * n.dot(&w);
        let speed = wt.norm();
        let trial = if speed > 0. {
            let t = wt / speed;
            let k = t.dot(&((b[a].inverse_inertia + b[d].inverse_inertia) * t));
            if k > 0. { r.impulse - t * (speed / k) } else { r.impulse }
        } else {
            r.impulse
        };
        let trial = trial - n * n.dot(&trial);
        let next = if trial.norm() > r.bound { trial.normalize() * r.bound } else { trial };
        let delta = next - r.impulse;
        active += 1;
        // A ±0 delta leaves every nonzero spin component unchanged (x + ±0 = x,
        // I·(±0) = ±0): skip the apply when no component is zero (exact).
        let nz = |s: &V| s.iter().all(|e| *e != 0.);
        if !(delta == V::zeros() && nz(&b[d].spin)) {
            b[d].spin += b[d].inverse_inertia * delta;
        }
        if !(delta == V::zeros() && nz(&b[a].spin)) {
            b[a].spin -= b[a].inverse_inertia * delta;
        }
        r.impulse = next;
        residual = residual.max(delta.norm_squared());
    }
    crate::narrow_profile::roll_counts(rows.len() as u64, active);
    residual
}

/// `sweep_with` for bounds that stay as they are: same rows, order and law, equal up to rounding. Works with squares, so a
/// row that stays within its bound needs one division and no root.
fn sweep_fast(rows: &mut [Row], b: &mut [Body]) -> f64 {
    let mut residual = 0f64;
    for r in rows.iter_mut() {
        if r.bound == 0. && r.impulse == V::zeros() {
            continue;
        }
        let [a, d] = r.pair;
        let n = r.normal;
        let (ia, id) = (b[a].inverse_inertia, b[d].inverse_inertia);
        let w = b[d].spin - b[a].spin;
        let wt = w - n * n.dot(&w);
        // Turning resistance along `wt`, times its square.
        let k = wt.dot(&(ia * wt + id * wt));
        let trial = if k > 0. { r.impulse - wt * (wt.norm_squared() / k) } else { r.impulse };
        let trial = trial - n * n.dot(&trial);
        let size = trial.norm_squared();
        let next = if size > r.bound * r.bound { trial * (r.bound / size.sqrt()) } else { trial };
        let delta = next - r.impulse;
        if delta == V::zeros() {
            continue;
        }
        b[d].spin += id * delta;
        b[a].spin -= ia * delta;
        r.impulse = next;
        residual = residual.max(delta.norm_squared());
    }
    residual
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::M;
    fn bodies(spin: V) -> [Body; 2] {
        [
            Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
            Body { velocity: V::zeros(), spin, inverse_mass: 1., inverse_inertia: M::identity() * 2. },
        ]
    }
    fn contact(load: f64) -> Contact {
        Contact { pair: [0, 1], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::z() * load, bias: 0., warm: None }
    }
    #[test]
    fn rolling_row_stops_within_bound_decelerates_beyond_and_ignores_normal_spin() {
        // bound = 0.01 * 10 = 0.1; stopping 0.1 rad/s needs 0.05 -> stops.
        let mut b = bodies(V::new(0.1, 0., 0.3));
        let mut r = rows(&[contact(10.)], |_, _| 0.01);
        sweep(&mut r, &mut b, &[]);
        assert!(b[1].spin.x.abs() < 1e-15 && b[1].spin.z == 0.3);
        // 1 rad/s needs 0.5 > 0.1 -> slows by exactly 2 * 0.1.
        let mut b = bodies(V::new(0., 1., 0.));
        let mut r = rows(&[contact(10.)], |_, _| 0.01);
        sweep(&mut r, &mut b, &[]);
        assert!((b[1].spin.y - 0.8).abs() < 1e-12);
        // No load: no row with the 0.6.5 warm bound; a zero-bound row (no
        // effect until the pair carries load) with the live bound.
        assert_eq!(rows(&[contact(0.)], |_, _| 0.01).is_empty(), !live());
    }
}
