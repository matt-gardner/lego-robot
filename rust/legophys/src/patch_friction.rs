//! Patch (manifold-level) friction for catalog pile pairs (0.6.6 candidate).
//!
//! Per-point Coulomb cones saturate on lightly loaded witnesses when PGS has
//! not converged the normal distribution, so a body resting below its
//! friction angle slides (live-pile creep, e.g. 20.6 deg support, mu 0.5).
//! Here each manifold's tangential friction is one 2D row at the witness
//! centroid bounded by mu * sum(Jn), plus one torsional row about the normal
//! bounded by mu * sum(Jn) * r_patch (mean witness distance from the centroid).
//! The per-point rows keep their normal equations and lose their own friction.
use super::{Body, Contact, V};

pub(crate) struct Patch {
    pub(crate) rows: Vec<usize>,
    pair: [usize; 2],
    normal: V,
    arms: [V; 2],
    mu: f64,
    radius: f64,
    pub(crate) tangent: V,
    pub(crate) twist: f64,
}

/// Build one patch per group of row indices (same manifold), from the rows'
/// current arms; warm impulses come from `warm` (tangent, twist).
pub(crate) fn build(contacts: &[Contact], groups: Vec<Vec<usize>>, warm: impl Fn(usize) -> (V, f64)) -> Vec<Patch> {
    groups
        .into_iter()
        .enumerate()
        .filter(|(_, g)| !g.is_empty())
        .map(|(gi, rows)| {
            let c0 = &contacts[rows[0]];
            let k = rows.len() as f64;
            let a0 = rows.iter().map(|&i| contacts[i].arms[0]).sum::<V>() / k;
            let a1 = rows.iter().map(|&i| contacts[i].arms[1]).sum::<V>() / k;
            let n = c0.normal;
            let radius = rows
                .iter()
                .map(|&i| {
                    let d = contacts[i].arms[0] - a0;
                    (d - n * n.dot(&d)).norm()
                })
                .sum::<f64>()
                / k;
            let (t, tw) = warm(gi);
            Patch { rows, pair: c0.pair, normal: n, arms: [a0, a1], mu: c0.friction, radius, tangent: t - n * n.dot(&t), twist: tw }
        })
        .collect()
}

fn angular(b: &mut Body, j: V) {
    b.spin += b.inverse_inertia * j;
}

/// Apply warm-start impulses of all patches.
pub(crate) fn warm_start(patches: &[Patch], b: &mut [Body]) {
    for p in patches {
        let [a, d] = p.pair;
        b[a].apply(p.arms[0], -p.tangent);
        b[d].apply(p.arms[1], p.tangent);
        angular(&mut b[a], -p.normal * p.twist);
        angular(&mut b[d], p.normal * p.twist);
    }
}

/// One projected sweep of all patch rows; bounds use the rows' current loads.
pub(crate) fn sweep(patches: &mut [Patch], contacts: &[Contact], b: &mut [Body]) -> f64 {
    let mut residual = 0f64;
    for p in patches.iter_mut() {
        let [a, d] = p.pair;
        let n = p.normal;
        let load: f64 = p.rows.iter().map(|&i| n.dot(&contacts[i].impulse).max(0.)).sum();
        let bound = p.mu * load;
        // Tangential 2D row at the centroid.
        let k = b[a].response(p.arms[0]) + b[d].response(p.arms[1]);
        let kn = n.dot(&(k * n));
        let kt = k.trace() - kn;
        let v = b[d].speed(p.arms[1]) - b[a].speed(p.arms[0]);
        let vt = v - n * n.dot(&v);
        let mut trial = if kt > 0. { p.tangent - vt * (2. / kt) } else { p.tangent };
        trial -= n * n.dot(&trial);
        if trial.norm() > bound {
            trial = if bound > 0. { trial.normalize() * bound } else { V::zeros() };
        }
        let delta = trial - p.tangent;
        b[a].apply(p.arms[0], -delta);
        b[d].apply(p.arms[1], delta);
        p.tangent = trial;
        residual = residual.max(delta.norm_squared());
        // Torsional row about the normal.
        let kw = n.dot(&((b[a].inverse_inertia + b[d].inverse_inertia) * n));
        let wn = n.dot(&(b[d].spin - b[a].spin));
        let limit = bound * p.radius;
        let tw = if kw > 0. { (p.twist - wn / kw).clamp(-limit, limit) } else { 0. };
        let dt = tw - p.twist;
        angular(&mut b[a], -n * dt);
        angular(&mut b[d], n * dt);
        p.twist = tw;
        residual = residual.max(dt * dt);
    }
    residual
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::M;
    #[test]
    fn patch_bound_is_mu_times_total_load_not_per_point() {
        // Two witnesses, loads 9 and 1: per-point cones would cap the light
        // one at 0.5; the patch holds a tangential demand of 4 (< 0.5 * 10).
        let mut b = [
            Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
            Body { velocity: V::new(4., 0., 0.), spin: V::zeros(), inverse_mass: 1., inverse_inertia: M::zeros() },
        ];
        let c = |x: f64, load: f64| Contact { pair: [0, 1], arms: [V::new(x, 0., 0.), V::new(x, 0., 0.)], normal: V::z(), friction: 0.5, impulse: V::z() * load, bias: 0. };
        let contacts = [c(-1., 9.), c(1., 1.)];
        let mut p = build(&contacts, vec![vec![0, 1]], |_| (V::zeros(), 0.));
        for _ in 0..4 {
            sweep(&mut p, &contacts, &mut b);
        }
        assert!(b[1].velocity.norm() < 1e-12, "{}", b[1].velocity);
        // Demand above mu * total (5) slides at the bound.
        b[1].velocity = V::new(8., 0., 0.);
        let mut p = build(&contacts, vec![vec![0, 1]], |_| (V::zeros(), 0.));
        sweep(&mut p, &contacts, &mut b);
        assert!((b[1].velocity.x - 3.).abs() < 1e-12);
    }
}
