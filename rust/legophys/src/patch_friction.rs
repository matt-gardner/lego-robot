//! Patch ("Simplified") friction for catalog pile pairs: a faithful port of
//! Rapier 0.29's `FrictionModel::Simplified`
//! (rapier3d-0.29.0 src/dynamics/solver/contact_constraint/
//!  contact_with_twist_friction.rs: `ContactWithTwistFrictionBuilder::generate`
//!  and `ContactWithTwistFriction::solve`; tangent/twist row solves in
//!  contact_constraint_element.rs: `ContactConstraintTangentPart::solve`,
//!  `ContactConstraintTwistPart::solve`; tangent basis in
//!  contact_constraint/mod.rs: `compute_tangent_contact_directions`).
//!
//! Per manifold chunk of at most MAX_MANIFOLD_POINTS = 4 touching rows:
//! - friction centre = mean of the chunk's contact points (`generate`, l.110-121);
//! - one 2D tangent row at the centre, tangent basis = direction of the bodies'
//!   relative LINEAR velocity projected on the tangent plane if its norm is
//!   >= 1e-4 (scene units), else an orthonormal fallback (`compute_tangent_contact_directions`);
//! - its limit = mu * sum of the chunk's CURRENT normal impulses, applied as a
//!   magnitude cap on the 2D impulse (`solve`: tangent_limit, `simd_cap_magnitude`);
//! - its 2D update is Rapier's line-search step along the velocity error:
//!   dλ = (d0²+d1²)/(d0² K00 + d1² K11 + d0 d1 2K01) · d (`ContactConstraintTangentPart::solve`, dim3);
//! - one twist row about the normal, effective mass 1/(n·I1⁻¹n + n·I2⁻¹n),
//!   limit = mu * Σ_i Jn_i · |p_i - centre| (`solve`: twist_limit), solved only
//!   when the chunk has more than one contact (`solve`: "if num_contacts > 1").
//! Position-level tangent anchor bias (`update`: (p1-p2)·t/h between
//! substeps) is available via `Patch::update` for substepped callers
//! (LEGOPHYS_SOLVER=rapier); with one step per tick it is never set.
//! Per-point rows keep their normal equations and carry no friction of their own.
use super::{Body, Contact, V};

/// rapier3d lib.rs (dim3): `pub const MAX_MANIFOLD_POINTS: usize = 4;`
pub(crate) const MAX_MANIFOLD_POINTS: usize = 4;
/// `compute_tangent_contact_directions`: `const THRESHOLD: Real = 1.0e-4;`
const TANGENT_THRESHOLD: f64 = 1e-4;

pub(crate) struct Patch {
    pub(crate) rows: Vec<usize>,
    pair: [usize; 2],
    normal: V,
    arms: [V; 2],
    t: [V; 2],
    k: [f64; 3],
    dists: Vec<f64>,
    twist_r: f64,
    mu: f64,
    pub(crate) tangent: V,
    pub(crate) twist: f64,
    /// Position-level tangent anchor bias (t0, t1), Rapier `update`:
    /// tangent rhs = (p1 - p2)·t / h between substeps. Zero unless
    /// `update` is called (one step per tick keeps it exactly 0).
    rhs: [f64; 2],
}

impl Patch {
    /// Rapier `ContactWithTwistFriction::update` tangent part: the friction
    /// centre on each body (local anchor = the tick-start arm) is moved by the
    /// body's accumulated substep delta (COM translation, rotation); the
    /// relative drift along the tangent basis over the substep length `h`
    /// becomes the tangent rhs. `deltas[i] = (dp, dq)` since the tick start.
    pub(crate) fn update(&mut self, deltas: &[(V, rapier3d::na::UnitQuaternion<f64>)], h: f64) {
        let [a, d] = self.pair;
        let [ra, rd] = self.arms;
        let ds = (deltas[d].0 + (deltas[d].1 * rd - rd)) - (deltas[a].0 + (deltas[a].1 * ra - ra));
        self.rhs = [self.t[0].dot(&ds) / h, self.t[1].dot(&ds) / h];
    }
    /// `remove_cfm_and_bias_from_rhs`: stabilization solves without the anchor.
    pub(crate) fn clear_bias(&mut self) {
        self.rhs = [0., 0.];
    }
}

/// Split each manifold group into chunks of MAX_MANIFOLD_POINTS rows (Rapier
/// generates one constraint per chunk of a manifold's solver contacts).
pub(crate) fn chunks(groups: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    groups.into_iter().flat_map(|g| g.chunks(MAX_MANIFOLD_POINTS).map(|c| c.to_vec()).collect::<Vec<_>>()).filter(|g| !g.is_empty()).collect()
}

fn orthonormal(n: V) -> V {
    let a = if n.x.abs() < 0.9 { V::x() } else { V::y() };
    let t = a - n * n.dot(&a);
    t / t.norm()
}

/// Build one patch per chunk; `mus[i]` is the pair friction of row i (rows
/// carry friction 0 afterwards). Warm impulses (world tangent, twist) from `warm`.
pub(crate) fn build(contacts: &[Contact], mus: &[f64], b: &[Body], groups: Vec<Vec<usize>>, warm: impl Fn(usize) -> (V, f64)) -> Vec<Patch> {
    groups
        .into_iter()
        .enumerate()
        .map(|(gi, rows)| {
            let c0 = &contacts[rows[0]];
            let [a, d] = c0.pair;
            let k = rows.len() as f64;
            let a0 = rows.iter().map(|&i| contacts[i].arms[0]).sum::<V>() / k;
            let a1 = rows.iter().map(|&i| contacts[i].arms[1]).sum::<V>() / k;
            let n = c0.normal;
            // Tangent basis from the relative linear velocity of the bodies.
            let rel = b[d].velocity - b[a].velocity;
            let mut t0 = rel - n * n.dot(&rel);
            let tn = t0.norm();
            t0 = if tn >= TANGENT_THRESHOLD { t0 / tn } else { orthonormal(n) };
            let t1 = n.cross(&t0);
            // K_jj = t·(im1+im2)t + (r1×t)·I1⁻¹(r1×t) + (r2×t)·I2⁻¹(r2×t); K01 cross term.
            let col = |t: V| {
                let (q1, q2) = (a0.cross(&t), a1.cross(&t));
                (q1, q2, b[a].inverse_inertia * q1, b[d].inverse_inertia * q2)
            };
            let (p0, s0, ip0, is0) = col(t0);
            let (p1, s1, ip1, is1) = col(t1);
            let im = b[a].inverse_mass + b[d].inverse_mass;
            let k00 = im + p0.dot(&ip0) + s0.dot(&is0);
            let k11 = im + p1.dot(&ip1) + s1.dot(&is1);
            let k01x2 = 2. * (ip0.dot(&p1) + is0.dot(&s1));
            let dists = rows.iter().map(|&i| (contacts[i].arms[0] - a0).norm()).collect();
            let kw = n.dot(&((b[a].inverse_inertia + b[d].inverse_inertia) * n));
            let (t, tw) = warm(gi);
            Patch {
                rows: rows.clone(), pair: c0.pair, normal: n, arms: [a0, a1], t: [t0, t1], k: [k00, k11, k01x2], dists,
                twist_r: if kw > 0. { 1. / kw } else { 0. }, mu: mus[rows[0]],
                tangent: t - n * n.dot(&t), twist: tw, rhs: [0., 0.],
            }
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
        if p.rows.len() > 1 {
            angular(&mut b[a], -p.normal * p.twist);
            angular(&mut b[d], p.normal * p.twist);
        }
    }
}

/// One projected sweep of all patch rows; limits use the rows' current loads.
pub(crate) fn sweep(patches: &mut [Patch], contacts: &[Contact], b: &mut [Body]) -> f64 {
    let mut residual = 0f64;
    for p in patches.iter_mut() {
        let [a, d] = p.pair;
        let n = p.normal;
        let (mut tangent_limit, mut twist_limit) = (0., 0.);
        for (&i, &dist) in p.rows.iter().zip(&p.dists) {
            let jn = n.dot(&contacts[i].impulse);
            tangent_limit += jn;
            twist_limit += jn * dist;
        }
        tangent_limit *= p.mu;
        twist_limit *= p.mu;
        // Tangent part (Rapier dim3 line-search step + magnitude cap).
        let v = b[d].speed(p.arms[1]) - b[a].speed(p.arms[0]);
        let (mut d0, mut d1) = (p.t[0].dot(&v), p.t[1].dot(&v));
        if p.rhs != [0., 0.] {
            // Only substepped callers set it; the 1-step path stays bit-identical.
            d0 += p.rhs[0];
            d1 += p.rhs[1];
        }
        let (d00, d11, d01) = (d0 * d0, d1 * d1, d0 * d1);
        let den = d00 * p.k[0] + d11 * p.k[1] + d01 * p.k[2];
        let old = [p.t[0].dot(&p.tangent), p.t[1].dot(&p.tangent)];
        let mut new = if den > 0. {
            let s = (d00 + d11) / den;
            [old[0] - s * d0, old[1] - s * d1]
        } else {
            old
        };
        let mag = (new[0] * new[0] + new[1] * new[1]).sqrt();
        let cap = tangent_limit.max(0.);
        if mag > cap {
            let f = if mag > 0. { cap / mag } else { 0. };
            new = [new[0] * f, new[1] * f];
        }
        let next = p.t[0] * new[0] + p.t[1] * new[1];
        let delta = next - p.tangent;
        b[a].apply(p.arms[0], -delta);
        b[d].apply(p.arms[1], delta);
        p.tangent = next;
        residual = residual.max(delta.norm_squared());
        // Twist part: only with more than one contact.
        if p.rows.len() > 1 {
            let wn = n.dot(&(b[d].spin - b[a].spin));
            let lim = twist_limit.max(0.);
            let tw = (p.twist - p.twist_r * wn).clamp(-lim, lim);
            let dt = tw - p.twist;
            angular(&mut b[a], -n * dt);
            angular(&mut b[d], n * dt);
            p.twist = tw;
            residual = residual.max(dt * dt);
        }
    }
    residual
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::M;
    #[test]
    fn patch_limit_is_mu_times_total_load_not_per_point() {
        // Two witnesses, loads 9 and 1: per-point cones would cap the light
        // one at 0.5; the patch holds a tangential demand of 4 (< 0.5 * 10).
        let mut b = [
            Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
            Body { velocity: V::new(4., 0., 0.), spin: V::zeros(), inverse_mass: 1., inverse_inertia: M::zeros() },
        ];
        let c = |x: f64, load: f64| Contact { pair: [0, 1], arms: [V::new(x, 0., 0.), V::new(x, 0., 0.)], normal: V::z(), friction: 0., impulse: V::z() * load, bias: 0. };
        let contacts = [c(-1., 9.), c(1., 1.)];
        let mus = [0.5, 0.5];
        let mut p = build(&contacts, &mus, &b, vec![vec![0, 1]], |_| (V::zeros(), 0.));
        for _ in 0..4 {
            sweep(&mut p, &contacts, &mut b);
        }
        assert!(b[1].velocity.norm() < 1e-12, "{}", b[1].velocity);
        // Demand above mu * total (5) slides at the cap.
        b[1].velocity = V::new(8., 0., 0.);
        let mut p = build(&contacts, &mus, &b, vec![vec![0, 1]], |_| (V::zeros(), 0.));
        sweep(&mut p, &contacts, &mut b);
        assert!((b[1].velocity.x - 3.).abs() < 1e-12, "{}", b[1].velocity);
    }
    #[test]
    fn manifold_split_into_chunks_of_four() {
        assert_eq!(chunks(vec![(0..9).collect()]).iter().map(|c| c.len()).collect::<Vec<_>>(), vec![4, 4, 1]);
    }
}
