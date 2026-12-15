//! Soft-step contact solver: a port of Box2D v3.1.1 "Soft Step" (Erin Catto,
//! "Solver2D", box2d.org/posts/2024/02/solver2d; src/solver.c stage order,
//! src/contact_solver.c b2PrepareOverflowContacts / b2WarmStartOverflowContacts
//! / b2SolveOverflowContacts / b2StoreOverflowImpulses, src/solver.h
//! b2MakeSoft, src/world.c softness setup). Extended to 3D with two friction
//! tangents and a circular cone on the accumulated tangent impulse.
//!
//! Per full step (collision once, anchors fixed):
//!   prepare: anchors, base separation, effective masses
//!   for each of SUBSTEPS substeps (h = dt / SUBSTEPS):
//!     integrate velocities (gravity * h)
//!     warm start
//!     solve, useBias = true (soft constraint: biasRate, massScale, impulseScale)
//!     integrate positions (delta position / delta rotation)
//!     relax, useBias = false
//!   restitution: not applied (engine restitution is 0)
//!   store impulses
//! Separation within the step: s = baseSeparation + n.(dpB + dqB rB - dpA - dqA rA);
//! s > 0 rows are speculative (bias s / h, Box2D rule). No position projection.
//! Box2D defaults: contactHertz 30 (capped at 0.125 / h), damping ratio 10,
//! static contacts at 2x hertz, max push 3 m/s (3000 mm/s), 4 substeps,
//! 1 solve + 1 relax iteration per substep.
//! Selected with LEGOPHYS_SOLVER=soft; catalog scenes without the arm only.
use crate::{Body, Contact, V};
use rapier3d::na::UnitQuaternion;

pub const SUBSTEPS: usize = 4;
/// Box2D's b2WorldDef.contactHertz. Box2D's default (30 Hz) is chosen for
/// metre-scale bodies: a resting soft contact settles at s = -g / omega^2
/// (derivable from b2SolveContact's soft row at equilibrium), 69 um at the
/// static 2 x 30 Hz, which is 14x the 5 um slop at Lego scale. Box2D allows
/// any contactHertz up to its stability cap 0.125 / h (world.c), so this
/// port uses the cap: 250 Hz dynamic / 500 Hz static at h = 0.5 ms, i.e.
/// 4 um / 1 um sink per body weight. LEGOPHYS_SOFT_HERTZ overrides (sweeps).
fn contact_hertz() -> f64 {
    static H: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *H.get_or_init(|| std::env::var("LEGOPHYS_SOFT_HERTZ").ok().and_then(|s| s.parse().ok()).unwrap_or(f64::INFINITY))
}
const DAMPING_RATIO: f64 = 10.;
const MAX_PUSH: f64 = 3000.;

#[derive(Clone, Copy)]
struct Softness {
    bias_rate: f64,
    mass_scale: f64,
    impulse_scale: f64,
}

/// b2MakeSoft (solver.h).
fn make_soft(hertz: f64, zeta: f64, h: f64) -> Softness {
    if hertz == 0. {
        return Softness { bias_rate: 0., mass_scale: 0., impulse_scale: 0. };
    }
    let omega = 2. * std::f64::consts::PI * hertz;
    let a1 = 2. * zeta + h * omega;
    let a2 = h * omega * a1;
    let a3 = 1. / (1. + a2);
    Softness { bias_rate: omega / a1, mass_scale: a2 * a3, impulse_scale: a3 }
}

pub fn enabled() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("LEGOPHYS_SOLVER").map(|v| v == "soft").unwrap_or(false))
}

struct Row {
    normal_mass: f64,
    tangents: [V; 2],
    tangent_mass: [f64; 2],
    base_separation: f64,
    soft: Softness,
}

fn tangent_basis(n: V) -> [V; 2] {
    let a = if n.x.abs() < 0.57 { V::x() } else if n.y.abs() < 0.57 { V::y() } else { V::z() };
    let t1 = n.cross(&a).normalize();
    [t1, n.cross(&t1)]
}

/// Runs one soft step. The caller has already added `gravity * dt` to every
/// dynamic body's velocity (removed here and re-added per substep).
/// `separations[i]` is row i's signed gap at collision time. Returns per-body
/// (centre-of-mass delta position, delta rotation) for the full step.
pub fn step(bodies: &mut [Body], contacts: &mut [Contact], separations: &[f64], dt: f64, gravity: V) -> Vec<(V, UnitQuaternion<f64>)> {
    let h = dt / SUBSTEPS as f64;
    let inv_h = 1. / h;
    let hertz = contact_hertz().min(0.125 * inv_h);
    let contact_soft = make_soft(hertz, DAMPING_RATIO, h);
    let static_soft = make_soft(2. * hertz, DAMPING_RATIO, h);
    for b in bodies.iter_mut() {
        if b.inverse_mass > 0. {
            b.velocity -= gravity * dt;
        }
    }
    let rows: Vec<Row> = contacts
        .iter()
        .zip(separations)
        .map(|(c, &sep)| {
            let [a, b] = c.pair;
            let [ra, rb] = c.arms;
            let k = bodies[a].response(ra) + bodies[b].response(rb);
            let n = c.normal;
            let kn = n.dot(&(k * n));
            let tangents = tangent_basis(n);
            let tangent_mass = tangents.map(|t| {
                let kt = t.dot(&(k * t));
                if kt > 0. { 1. / kt } else { 0. }
            });
            let fixed = bodies[a].inverse_mass == 0. || bodies[b].inverse_mass == 0.;
            Row {
                normal_mass: if kn > 0. { 1. / kn } else { 0. },
                tangents,
                tangent_mass,
                base_separation: sep,
                soft: if fixed { static_soft } else { contact_soft },
            }
        })
        .collect();
    let mut dp = vec![V::zeros(); bodies.len()];
    let mut dq = vec![UnitQuaternion::identity(); bodies.len()];
    for _ in 0..SUBSTEPS {
        for b in bodies.iter_mut() {
            if b.inverse_mass > 0. {
                b.velocity += gravity * h;
            }
        }
        for c in contacts.iter() {
            c.apply(bodies, c.impulse);
        }
        solve(bodies, contacts, &rows, &dp, &dq, inv_h, true);
        for (i, b) in bodies.iter().enumerate() {
            if b.inverse_mass == 0. {
                continue;
            }
            dp[i] += b.velocity * h;
            dq[i] = UnitQuaternion::from_scaled_axis(b.spin * h) * dq[i];
        }
        solve(bodies, contacts, &rows, &dp, &dq, inv_h, false);
    }
    dp.into_iter().zip(dq).collect()
}

fn solve(bodies: &mut [Body], contacts: &mut [Contact], rows: &[Row], dp: &[V], dq: &[UnitQuaternion<f64>], inv_h: f64, use_bias: bool) {
    for (c, row) in contacts.iter_mut().zip(rows) {
        let [a, b] = c.pair;
        let [ra, rb] = c.arms;
        let n = c.normal;
        let ds = (dp[b] + (dq[b] * rb - rb)) - (dp[a] + (dq[a] * ra - ra));
        let s = row.base_separation + ds.dot(&n);
        let (mut bias, mut mass_scale, mut impulse_scale) = (0., 1., 0.);
        if s > 0. {
            bias = s * inv_h;
        } else if use_bias {
            bias = (row.soft.bias_rate * s).max(-MAX_PUSH);
            mass_scale = row.soft.mass_scale;
            impulse_scale = row.soft.impulse_scale;
        }
        let vn = n.dot(&(bodies[b].speed(rb) - bodies[a].speed(ra)));
        let old = n.dot(&c.impulse);
        let tangent_old = c.impulse - n * old;
        let incr = -row.normal_mass * mass_scale * (vn + bias) - impulse_scale * old;
        let new = (old + incr).max(0.);
        c.apply(bodies, n * (new - old));
        let mut tangent = tangent_old;
        for (t, m) in row.tangents.iter().zip(row.tangent_mass) {
            let vt = t.dot(&(bodies[b].speed(rb) - bodies[a].speed(ra)));
            let dt_imp = *t * (-m * vt);
            c.apply(bodies, dt_imp);
            tangent += dt_imp;
        }
        let max = c.friction * new;
        if tangent.norm_squared() > max * max {
            let clamped = if max > 0. { tangent.normalize() * max } else { V::zeros() };
            c.apply(bodies, clamped - tangent);
            tangent = clamped;
        }
        c.impulse = n * new + tangent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::M;

    fn body(inverse_mass: f64) -> Body {
        Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() }
    }
    fn ground_row() -> Vec<Contact> {
        vec![Contact { pair: [0, 1], arms: [V::zeros(); 2], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0. }]
    }

    #[test]
    fn make_soft_matches_box2d_formula() {
        let h = 1. / 240.;
        let s = make_soft(30., 10., h);
        let omega = 2. * std::f64::consts::PI * 30.;
        let a1 = 20. + h * omega;
        assert!((s.bias_rate - omega / a1).abs() < 1e-12);
        assert!((s.mass_scale - h * omega * a1 / (1. + h * omega * a1)).abs() < 1e-12);
        assert!((s.impulse_scale - 1. / (1. + h * omega * a1)).abs() < 1e-12);
    }

    fn run(deg: f64, steps: usize) -> (V, Vec<Contact>) {
        let a = deg.to_radians();
        let g = 9810. * V::new(a.sin(), 0., -a.cos());
        let mut b = [body(0.), body(1.)];
        let mut c = ground_row();
        let mut p = V::zeros();
        for _ in 0..steps {
            b[1].velocity += g * 0.002;
            let d = step(&mut b, &mut c, &[p.z], 0.002, g);
            p += d[1].0;
        }
        (p, c)
    }

    #[test]
    fn resting_point_holds_weight_with_bounded_soft_sink() {
        // Box2D's soft contact rests at a small steady overlap (no drift).
        let (p1, _) = run(0., 250);
        let (p, c) = run(0., 500);
        assert!(p.z > -0.005 && (p.z - p1.z).abs() < 1e-4 && p.x.abs() < 1e-9, "sink {p} vs {p1}");
        // equilibrium of the soft row: s = -g / omega^2 (static 2 x 250 Hz)
        let w = 2. * std::f64::consts::PI * 500.;
        assert!((p.z + 9810. / (w * w)).abs() < 2e-4, "sink {} vs analytic {}", p.z, -9810. / (w * w));
        assert!((c[0].impulse.z - 9810. * 0.002 / SUBSTEPS as f64).abs() < 1e-6, "{}", c[0].impulse.z);
    }

    #[test]
    fn incline_sticks_below_and_slides_at_the_analytic_rate_above_atan_mu() {
        let (p, _) = run(20., 250);
        assert!(p.x.abs() < 1e-3, "stick {p}");
        let a = 35f64.to_radians();
        let (p, _) = run(35., 250);
        let expected = 0.5 * 9810. * (a.sin() - 0.5 * a.cos()) * 0.25;
        assert!((p.x - expected).abs() < 0.02 * expected, "slide {} vs {expected}", p.x);
    }
}
