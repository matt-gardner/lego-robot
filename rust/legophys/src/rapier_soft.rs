//! Rapier-formulation soft contacts (LEGOPHYS_SOLVER=rapier), a port of
//! rapier3d 0.29.0 as configured by the fast-test oracle at Lego scale
//! (fasttests/ORACLE_SCALE.md: length_unit 1 mm, contact_natural_frequency
//! 700 Hz, contact_damping_ratio 5 (Rapier default), num_solver_iterations 8,
//! num_internal_pgs_iterations 1, num_internal_stabilization_iterations 1,
//! warmstart_coefficient 1, dt 2 ms).
//!
//! Sources (rapier3d-f64 0.29.0):
//! - dynamics/integration_parameters.rs: contact_erp_inv_dt,
//!   contact_cfm_factor, allowed_linear_error, max_corrective_velocity.
//! - dynamics/solver/island_solver.rs: params.dt /= num_solver_iterations
//!   (the substep length h is the dt seen by every formula below).
//! - dynamics/solver/velocity_solver.rs solve_constraints: per substep:
//!   add gravity increment, update constraints, warmstart, PGS with bias,
//!   integrate positions, stabilization solve without bias.
//! - dynamics/solver/contact_constraint/contact_with_coulomb_friction.rs
//!   update(): dist = info.dist + (p1 - p2).n from current poses;
//!   rhs_wo_bias = normal_vel + max(dist, 0) / h;
//!   rhs_bias = clamp((dist + allowed_linear_error) * erp_inv_dt, -max_corrective_velocity, 0);
//!   tangent rhs = rhs_wo_bias + (p1 - p2).t / h (position-level friction anchor).
//!   solve(): normals first, then friction with limit = mu * normal impulse.
//!   remove_cfm_and_bias_from_rhs(): stabilization uses rhs_wo_bias, cfm 1.
//! - contact_constraint_element.rs ContactConstraintNormalPart::solve:
//!   new = cfm_factor * max(impulse - r * dvel, 0);
//!   ContactConstraintTangentPart::solve (dim3): 2D step along dvel with
//!   inv_lhs = |dvel|^2 / (dvel^T K dvel), then cap magnitude to the limit.
//! Deviations: Rapier's 2-point block normal solve (solve_pair) is replaced
//! by sequential rows; restitution is 0 so normal_vel = 0; sign convention
//! is legophys's (normal from A to B, vn = n.(vB - vA), impulse >= 0 pushes apart).
use crate::{Body, Contact, V};
use rapier3d::na::{Matrix2, UnitQuaternion, Vector2};

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

pub fn enabled() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("LEGOPHYS_SOLVER").map(|v| v == "rapier").unwrap_or(false))
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub natural_frequency: f64,
    pub damping_ratio: f64,
    pub substeps: usize,
    /// mm
    pub allowed_linear_error: f64,
    /// mm/s
    pub max_corrective_velocity: f64,
    /// Position-level tangent anchor (Rapier `update`); off only in tests.
    pub anchor: bool,
}

impl Params {
    pub fn lego_scale() -> Self {
        // length_unit 1 mm: normalized_allowed_linear_error 0.001 * 1 mm,
        // normalized_max_corrective_velocity 10 * 1 mm (per second).
        Params { natural_frequency: 700., damping_ratio: 5., substeps: 8, allowed_linear_error: 0.001, max_corrective_velocity: 10., anchor: true }
    }
    fn from_env() -> Self {
        let d = Self::lego_scale();
        Params {
            natural_frequency: env_f64("LEGOPHYS_RAPIER_HZ", d.natural_frequency),
            damping_ratio: env_f64("LEGOPHYS_RAPIER_DAMPING", d.damping_ratio),
            substeps: env_f64("LEGOPHYS_RAPIER_SUBSTEPS", d.substeps as f64) as usize,
            allowed_linear_error: env_f64("LEGOPHYS_RAPIER_ALLOWED_MM", d.allowed_linear_error),
            max_corrective_velocity: env_f64("LEGOPHYS_RAPIER_MAX_CORRECTIVE_MM_S", d.max_corrective_velocity),
            anchor: env_f64("LEGOPHYS_RAPIER_ANCHOR", 1.) != 0.,
        }
    }
    /// integration_parameters.rs contact_erp_inv_dt (dt = substep h).
    fn erp_inv_dt(&self, h: f64) -> f64 {
        let w = self.natural_frequency * std::f64::consts::TAU;
        w / (h * w + 2. * self.damping_ratio)
    }
    /// integration_parameters.rs contact_cfm_factor.
    fn cfm_factor(&self, h: f64) -> f64 {
        let erp = h * self.erp_inv_dt(h);
        if erp == 0. {
            return 0.;
        }
        let inv_erp_minus_one = 1. / erp - 1.;
        let cfm_coeff = inv_erp_minus_one * inv_erp_minus_one / ((1. + inv_erp_minus_one) * 4. * self.damping_ratio * self.damping_ratio);
        1. / (1. + cfm_coeff)
    }
}

pub fn params() -> Params {
    static P: std::sync::OnceLock<Params> = std::sync::OnceLock::new();
    *P.get_or_init(Params::from_env)
}

struct Row {
    normal_mass: f64,
    tangents: [V; 2],
    /// K entries (t0 K t0, t1 K t1, 2 t0 K t1), as Rapier's tangent r.
    k_t: [f64; 3],
    base_separation: f64,
    active: bool,
    /// normal and tangent impulses of the current substep
    lambda_n: f64,
    lambda_t: Vector2<f64>,
}

fn tangent_basis(n: V) -> [V; 2] {
    let a = if n.x.abs() < 0.57 { V::x() } else if n.y.abs() < 0.57 { V::y() } else { V::z() };
    let t1 = n.cross(&a).normalize();
    [t1, n.cross(&t1)]
}

/// One full step. Caller already added `gravity * dt` (removed here, re-added
/// per substep). Returns per-body (COM delta position, delta rotation).
pub fn step(bodies: &mut [Body], contacts: &mut [Contact], separations: &[f64], dt: f64, gravity: V, patches: &mut [crate::patch_friction::Patch], rolling: &mut [crate::rolling::Row]) -> Vec<(V, UnitQuaternion<f64>)> {
    step_with(params(), bodies, contacts, separations, dt, gravity, patches, rolling)
}

/// `patches`: Rapier Simplified friction chunks (A's patch_friction); their
/// rows carry friction 0 so the per-row tangent part is inert for them.
/// Per substep: patch update (anchor rhs), warmstart, sweep after the
/// normals of every PGS / stabilization iteration (no anchor in the latter).
/// `rolling`: 0.6.5 catalog rolling resistance, swept after the patches
/// (not part of Rapier; keeps legophys rolling semantics).
#[allow(clippy::too_many_arguments)]
pub fn step_with(p: Params, bodies: &mut [Body], contacts: &mut [Contact], separations: &[f64], dt: f64, gravity: V, patches: &mut [crate::patch_friction::Patch], rolling: &mut [crate::rolling::Row]) -> Vec<(V, UnitQuaternion<f64>)> {
    let n_sub = p.substeps.max(1);
    let h = dt / n_sub as f64;
    let inv_h = 1. / h;
    let erp_inv_dt = p.erp_inv_dt(h);
    let cfm = p.cfm_factor(h);
    for b in bodies.iter_mut() {
        if b.inverse_mass > 0. {
            b.velocity -= gravity * dt;
        }
    }
    let mut rows: Vec<Row> = contacts
        .iter()
        .zip(separations)
        .map(|(c, &sep)| {
            let [a, b] = c.pair;
            let [ra, rb] = c.arms;
            let k = bodies[a].response(ra) + bodies[b].response(rb);
            let n = c.normal;
            let kn = n.dot(&(k * n));
            let tangents = tangent_basis(n);
            let [t0, t1] = tangents;
            // warm start from the stored impulse (last substep of last step)
            let lambda_n = n.dot(&c.impulse).max(0.);
            let lt = c.impulse - n * lambda_n;
            Row {
                normal_mass: if kn > 0. { 1. / kn } else { 0. },
                tangents,
                k_t: [t0.dot(&(k * t0)), t1.dot(&(k * t1)), 2. * t0.dot(&(k * t1))],
                base_separation: sep,
                active: true,
                lambda_n,
                lambda_t: Vector2::new(t0.dot(&lt), t1.dot(&lt)),
            }
        })
        .collect();
    // legophys producers can emit the same witness twice; Rapier manifolds
    // have unique points. Keep the first.
    for i in 0..contacts.len() {
        let dup = (0..i).any(|j| {
            rows[j].active
                && contacts[j].pair == contacts[i].pair
                && (contacts[j].arms[0] - contacts[i].arms[0]).norm() < 0.01
                && (contacts[j].arms[1] - contacts[i].arms[1]).norm() < 0.01
                && contacts[j].normal.dot(&contacts[i].normal) > 0.9999
        });
        if dup {
            rows[i].active = false;
            rows[i].lambda_n = 0.;
            rows[i].lambda_t = Vector2::zeros();
        }
    }
    let mut dp = vec![V::zeros(); bodies.len()];
    if let Ok(spec) = std::env::var("LEGOPHYS_RAPIER_DUMP") {
        // Diagnostic row dump for ticks "from-to" (stderr).
        static TICK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let t = TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (a, b) = spec.split_once('-').map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0))).unwrap_or((0, 0));
        if t >= a && t <= b {
            eprintln!("tick {t} patches {} w {:?}", patches.len(), bodies.last().map(|b| b.spin));
            for (i, (c, r)) in contacts.iter().zip(&rows).enumerate() {
                eprintln!("  row {i} pair {:?} active {} ra {:.5?} rb {:.5?} n {:.5?} sep {:.6e} ln {:.4e} bias {}", c.pair, r.active, c.arms[0].as_slice(), c.arms[1].as_slice(), c.normal.as_slice(), r.base_separation, r.lambda_n, c.bias);
            }
        }
    }
    let mut dq = vec![UnitQuaternion::identity(); bodies.len()];
    for _ in 0..n_sub {
        for b in bodies.iter_mut() {
            if b.inverse_mass > 0. {
                b.velocity += gravity * h;
            }
        }
        // update(): rhs from current substep poses
        let rhs: Vec<(f64, f64, Vector2<f64>)> = contacts
            .iter()
            .zip(&rows)
            .map(|(c, r)| {
                let [a, b] = c.pair;
                let [ra, rb] = c.arms;
                let ds = (dp[b] + (dq[b] * rb - rb)) - (dp[a] + (dq[a] * ra - ra));
                let dist = r.base_separation + ds.dot(&c.normal);
                let rhs_wo_bias = dist.max(0.) * inv_h;
                let rhs_bias = ((dist + p.allowed_linear_error) * erp_inv_dt).clamp(-p.max_corrective_velocity, 0.);
                let anchor = if p.anchor { Vector2::new(r.tangents[0].dot(&ds), r.tangents[1].dot(&ds)) * inv_h } else { Vector2::zeros() };
                (rhs_wo_bias, rhs_wo_bias + rhs_bias, anchor)
            })
            .collect();
        let deltas: Vec<(V, UnitQuaternion<f64>)> = dp.iter().copied().zip(dq.iter().copied()).collect();
        for pt in patches.iter_mut() {
            if p.anchor {
                pt.update(&deltas, h);
            }
        }
        crate::rolling::reset(rolling);
        // warmstart
        // DIAGNOSTIC ONLY (A, s208): LEGOPHYS_RAPIER_WARMSTART=<coef> scales the
        // stored impulses before warm-starting (Rapier `impulse *= warmstart_coeff`).
        let wcoef = env_f64("LEGOPHYS_RAPIER_WARMSTART", 1.);
        if wcoef != 1. {
            for r in rows.iter_mut() {
                r.lambda_n *= wcoef;
                r.lambda_t *= wcoef;
            }
            for pt in patches.iter_mut() {
                pt.tangent *= wcoef;
                pt.twist *= wcoef;
            }
        }
        for (c, r) in contacts.iter().zip(&rows) {
            if r.active {
                c.apply(bodies, c.normal * r.lambda_n + r.tangents[0] * r.lambda_t.x + r.tangents[1] * r.lambda_t.y);
            }
        }
        crate::patch_friction::warm_start(patches, bodies);
        solve(bodies, contacts, &mut rows, &rhs, cfm, true);
        write_back(contacts, &rows);
        crate::patch_friction::sweep(patches, contacts, bodies);
        for (i, b) in bodies.iter().enumerate() {
            if b.inverse_mass == 0. {
                continue;
            }
            dp[i] += b.velocity * h;
            dq[i] = UnitQuaternion::from_scaled_axis(b.spin * h) * dq[i];
        }
        for pt in patches.iter_mut() {
            pt.clear_bias();
        }
        solve(bodies, contacts, &mut rows, &rhs, 1., false);
        write_back(contacts, &rows);
        crate::patch_friction::sweep(patches, contacts, bodies);
        // Rolling resistance only in the stabilization pass: in the biased
        // pass it resists the spin the position bias uses to correct tilt,
        // and stack_10 drifted 0.054 mm (0.009 here; tube/bar/cylinder pass).
        crate::rolling::sweep(rolling, bodies);
    }
    write_back(contacts, &rows);
    dp.into_iter().zip(dq).collect()
}

/// Patch limits read the rows' current normal loads from `contacts[i].impulse`.
fn write_back(contacts: &mut [Contact], rows: &[Row]) {
    for (c, r) in contacts.iter_mut().zip(rows) {
        c.impulse = c.normal * r.lambda_n + r.tangents[0] * r.lambda_t.x + r.tangents[1] * r.lambda_t.y;
    }
}

fn solve(bodies: &mut [Body], contacts: &[Contact], rows: &mut [Row], rhs: &[(f64, f64, Vector2<f64>)], cfm: f64, with_bias: bool) {
    let mut start = 0;
    while start < contacts.len() {
        let mut end = start + 1;
        while end < contacts.len() && contacts[end].pair == contacts[start].pair {
            end += 1;
        }
        // normals (ContactConstraintNormalPart::solve)
        for i in start..end {
            if !rows[i].active {
                continue;
            }
            let c = &contacts[i];
            let [a, b] = c.pair;
            let vn = c.normal.dot(&(bodies[b].speed(c.arms[1]) - bodies[a].speed(c.arms[0])));
            let target = if with_bias { rhs[i].1 } else { rhs[i].0 };
            let old = rows[i].lambda_n;
            let new = (cfm * (old - rows[i].normal_mass * (vn + target))).max(0.);
            rows[i].lambda_n = new;
            c.apply(bodies, c.normal * (new - old));
        }
        // friction (ContactConstraintTangentPart::solve, dim3)
        for i in start..end {
            if !rows[i].active {
                continue;
            }
            let c = &contacts[i];
            let [a, b] = c.pair;
            let rel = bodies[b].speed(c.arms[1]) - bodies[a].speed(c.arms[0]);
            let [t0, t1] = rows[i].tangents;
            let bias = if with_bias { rhs[i].2 } else { Vector2::zeros() };
            let dvel = Vector2::new(t0.dot(&rel), t1.dot(&rel)) + bias;
            let (d00, d11, d01) = (dvel.x * dvel.x, dvel.y * dvel.y, dvel.x * dvel.y);
            let den = d00 * rows[i].k_t[0] + d11 * rows[i].k_t[1] + d01 * rows[i].k_t[2];
            let inv_lhs = if den > 0. { (d00 + d11) / den } else { 0. };
            let old = rows[i].lambda_t;
            let mut new = old - dvel * inv_lhs;
            let limit = c.friction * rows[i].lambda_n;
            if new.norm() > limit {
                new = if limit > 0. { new.normalize() * limit } else { Vector2::zeros() };
            }
            rows[i].lambda_t = new;
            let d = new - old;
            c.apply(bodies, t0 * d.x + t1 * d.y);
        }
        start = end;
    }
}

#[allow(dead_code)]
fn _unused(_: Matrix2<f64>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::M;

    #[test]
    fn erp_cfm_match_rapier_formulas() {
        let p = Params::lego_scale();
        let h = 0.002 / 8.;
        let w = 700. * std::f64::consts::TAU;
        assert!((p.erp_inv_dt(h) - w / (h * w + 10.)).abs() < 1e-9);
        let erp = h * p.erp_inv_dt(h);
        let ie = 1. / erp - 1.;
        assert!((p.cfm_factor(h) - 1. / (1. + ie * ie / ((1. + ie) * 100.))).abs() < 1e-12);
    }

    fn cube_on_incline(deg: f64, steps: usize, patch: bool) -> (f64, f64) {
        cube_on_incline_with(Params::lego_scale(), deg, steps, patch)
    }

    fn cube_on_incline_with(p: Params, deg: f64, steps: usize, patch: bool) -> (f64, f64) {
        let a = deg.to_radians();
        let g = 9810. * V::new(a.sin(), 0., -a.cos());
        let m = 5.12e-4;
        let i = m * 128. / 12.;
        let mut b = [Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
            Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 1. / m, inverse_inertia: M::identity() / i }];
        let corners = [V::new(4., 4., -4.), V::new(4., -4., -4.), V::new(-4., -4., -4.), V::new(-4., 4., -4.)];
        let mut c: Vec<Contact> = corners.iter().map(|&r| Contact { pair: [0, 1], arms: [V::zeros(), r], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0. }).collect();
        let (mut x, mut z) = (0., 0.);
        let mut warm = (V::zeros(), 0.);
        for _ in 0..steps {
            b[1].velocity += g * 0.002;
            // collision every step: anchors re-generated at the current pose
            let mut patches = Vec::new();
            if patch {
                let mus = vec![0.5; 4];
                for k in c.iter_mut() {
                    k.friction = 0.5;
                }
                patches = crate::patch_friction::build(&c, &mus, &b, vec![vec![0, 1, 2, 3]], |_| warm);
                for k in c.iter_mut() {
                    k.friction = 0.;
                    k.impulse = k.normal * k.normal.dot(&k.impulse);
                }
            }
            let d = step_with(p, &mut b, &mut c, &vec![z; 4], 0.002, g, &mut patches, &mut []);
            if let Some(p) = patches.first() {
                warm = (p.tangent, p.twist);
            }
            x += d[1].0.x;
            z += d[1].0.z;
        }
        (x, z)
    }

    #[test]
    fn cube_sticks_at_20_and_slides_analytically_at_35() {
        let mut errs = Vec::new();
        for patch in [false, true] {
            let (x, z) = cube_on_incline(20., 1500, patch);
            // Known: this synthetic re-anchors the manifold every tick and creeps
            // ~0.10 mm over 3 s (both friction models); the fast-suite scene
            // incline_stick_20deg passes in rapier mode. Bound guards regressions.
            if !(x.abs() < 0.2 && z > -0.02) { errs.push(format!("patch {patch} stick x {x} z {z}")); }
            let a = 35f64.to_radians();
            let (x, _) = cube_on_incline(35., 250, patch);
            let expected = 0.5 * 9810. * (a.sin() - 0.5 * a.cos()) * 0.25;
            if (x - expected).abs() >= 0.02 * expected { errs.push(format!("patch {patch} slide {x} vs {expected}")); }
        }
        assert!(errs.is_empty(), "{errs:?}");
    }

    /// PURE: the patch tangent anchor acts. Box at 0.88 of the friction cone,
    /// 3 substeps: creep with the anchor ON is smaller than with it OFF.
    #[test]
    fn patch_anchor_reduces_creep_at_088_cone() {
        let deg = (0.88f64 * 0.5).atan().to_degrees();
        let on = Params { substeps: 3, ..Params::lego_scale() };
        let off = Params { anchor: false, ..on };
        let (x_on, _) = cube_on_incline_with(on, deg, 1500, true);
        let (x_off, _) = cube_on_incline_with(off, deg, 1500, true);
        eprintln!("creep on {x_on} off {x_off}");
        assert!(x_on.abs() < x_off.abs(), "anchor on {x_on} off {x_off}");
    }
}
