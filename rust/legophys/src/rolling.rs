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

pub(crate) struct Row {
    pair: [usize; 2],
    normal: V,
    bound: f64,
    impulse: V,
    /// mu_r of the pair (scene mm), for `rebound`.
    mu: f64,
}

/// One row per contacting pair, with mu(a, b) in scene units (mm).
pub(crate) fn rows(contacts: &[Contact], mu: impl Fn(usize, usize) -> f64) -> Vec<Row> {
    let mut rows = rows_all(contacts, mu);
    rows.retain(|r| r.bound > 0.);
    rows
}

/// As `rows`, keeping pairs whose warm load is zero (substepped callers
/// rebound them from the current substep's loads).
pub(crate) fn rows_all(contacts: &[Contact], mu: impl Fn(usize, usize) -> f64) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    for c in contacts {
        let load = c.normal.dot(&c.impulse).max(0.);
        let m = mu(c.pair[0], c.pair[1]);
        match rows.iter_mut().find(|r| r.pair == c.pair) {
            Some(r) => r.bound += load * m,
            None => rows.push(Row {
                pair: c.pair,
                normal: c.normal,
                bound: load * m,
                impulse: V::zeros(),
                mu: m,
            }),
        }
    }
    rows
}

/// Substepped callers (rapier mode): bound each row by mu_r times the pair's
/// CURRENT normal load (`contacts[i].impulse` after the substep's normal
/// solve). The tick-start warm load is zero whenever a rolling body moves its
/// contact by more than the warm-transfer radius per tick (a 1 mm pin rolling
/// at 480 mm/s on the table never decelerated: generation_v22_s3).
pub(crate) fn rebound(rows: &mut [Row], contacts: &[Contact]) {
    for r in rows.iter_mut() {
        r.bound = 0.;
    }
    for c in contacts {
        if let Some(r) = rows.iter_mut().find(|r| r.pair == c.pair) {
            r.bound += c.normal.dot(&c.impulse).max(0.) * r.mu;
        }
    }
}

/// Substepped callers (rapier mode): bounds are per-substep loads, so the
/// accumulated impulse restarts every substep (no warm start, as per tick).
pub(crate) fn reset(rows: &mut [Row]) {
    for r in rows {
        r.impulse = V::zeros();
    }
}

/// One projected sweep; returns the largest squared impulse update.
pub(crate) fn sweep(rows: &mut [Row], b: &mut [Body]) -> f64 {
    let mut residual = 0f64;
    for r in rows.iter_mut() {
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
        b[d].spin += b[d].inverse_inertia * delta;
        b[a].spin -= b[a].inverse_inertia * delta;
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
        Contact { pair: [0, 1], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::z() * load, bias: 0. }
    }
    #[test]
    fn rolling_row_stops_within_bound_decelerates_beyond_and_ignores_normal_spin() {
        // bound = 0.01 * 10 = 0.1; stopping 0.1 rad/s needs 0.05 -> stops.
        let mut b = bodies(V::new(0.1, 0., 0.3));
        let mut r = rows(&[contact(10.)], |_, _| 0.01);
        sweep(&mut r, &mut b);
        assert!(b[1].spin.x.abs() < 1e-15 && b[1].spin.z == 0.3);
        // 1 rad/s needs 0.5 > 0.1 -> slows by exactly 2 * 0.1.
        let mut b = bodies(V::new(0., 1., 0.));
        let mut r = rows(&[contact(10.)], |_, _| 0.01);
        sweep(&mut r, &mut b);
        assert!((b[1].spin.y - 0.8).abs() < 1e-12);
        // No load, no row.
        assert!(rows(&[contact(0.)], |_, _| 0.01).is_empty());
    }
}
