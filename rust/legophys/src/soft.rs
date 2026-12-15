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
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or(default)
}
/// Box2D's b2WorldDef subStepCount (default 4); LEGOPHYS_SOFT_SUBSTEPS overrides.
fn substeps() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("LEGOPHYS_SOFT_SUBSTEPS", SUBSTEPS))
}
/// Box2D's ITERATIONS / RELAX_ITERATIONS (solver.c, both 1).
fn iterations() -> (usize, usize) {
    static N: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *N.get_or_init(|| (env_usize("LEGOPHYS_SOFT_ITERS", 1), env_usize("LEGOPHYS_SOFT_RELAX", 1)))
}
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
    /// Inverse of the 2x2 tangent-plane effective mass (rows: t1, t2). The
    /// two tangents are solved as one block, then projected onto the circular
    /// cone (Rapier's 3D friction); per-axis sequential updates with unequal
    /// axis masses skewed the impulse off the slip direction (0.468 vs 0.5).
    tangent_mass: rapier3d::na::Matrix2<f64>,
    base_separation: f64,
    soft: Softness,
    /// false for a duplicate of an earlier row of the same pair (same point
    /// within 10 um, same normal): legophys producers can emit one witness
    /// twice; Box2D's manifold has unique points, and with one iteration
    /// per pass a duplicate doubles that corner's friction (yaw spin-up on
    /// the 35 deg incline).
    active: bool,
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
    let h = dt / substeps() as f64;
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
            let tangent_mass = {
                let [t1, t2] = tangents;
                let m = rapier3d::na::Matrix2::new(t1.dot(&(k * t1)), t1.dot(&(k * t2)), t2.dot(&(k * t1)), t2.dot(&(k * t2)));
                m.try_inverse().unwrap_or_else(rapier3d::na::Matrix2::zeros)
            };
            let fixed = bodies[a].inverse_mass == 0. || bodies[b].inverse_mass == 0.;
            Row {
                normal_mass: if kn > 0. { 1. / kn } else { 0. },
                tangents,
                tangent_mass,
                base_separation: sep,
                soft: if fixed { static_soft } else { contact_soft },
                active: true,
            }
        })
        .collect();
    let mut rows = rows;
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
            contacts[i].impulse = V::zeros();
        }
    }
    let mut dp = vec![V::zeros(); bodies.len()];
    let mut dq = vec![UnitQuaternion::identity(); bodies.len()];
    let (iters, relax) = iterations();
    for _ in 0..substeps() {
        for b in bodies.iter_mut() {
            if b.inverse_mass > 0. {
                b.velocity += gravity * h;
            }
        }
        for (c, row) in contacts.iter().zip(&rows) {
            if row.active {
                c.apply(bodies, c.impulse);
            }
        }
        for _ in 0..iters {
            solve(bodies, contacts, &rows, &dp, &dq, inv_h, true);
        }
        for (i, b) in bodies.iter().enumerate() {
            if b.inverse_mass == 0. {
                continue;
            }
            dp[i] += b.velocity * h;
            dq[i] = UnitQuaternion::from_scaled_axis(b.spin * h) * dq[i];
        }
        for _ in 0..relax {
            solve(bodies, contacts, &rows, &dp, &dq, inv_h, false);
        }
    }
    dp.into_iter().zip(dq).collect()
}

fn solve(bodies: &mut [Body], contacts: &mut [Contact], rows: &[Row], dp: &[V], dq: &[UnitQuaternion<f64>], inv_h: f64, use_bias: bool) {
    // b2SolveOverflowContacts: per constraint (body pair), all normal points
    // first, then friction for all points. Rows of one pair are contiguous.
    let mut start = 0;
    while start < contacts.len() {
        let mut end = start + 1;
        while end < contacts.len() && contacts[end].pair == contacts[start].pair {
            end += 1;
        }
        for i in start..end {
            if rows[i].active {
                normal(bodies, &mut contacts[i], &rows[i], dp, dq, inv_h, use_bias);
            }
        }
        for i in start..end {
            if rows[i].active {
                friction(bodies, &mut contacts[i], &rows[i]);
            }
        }
        start = end;
    }
}

fn normal(bodies: &mut [Body], c: &mut Contact, row: &Row, dp: &[V], dq: &[UnitQuaternion<f64>], inv_h: f64, use_bias: bool) {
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
    let tangent = c.impulse - n * old;
    let incr = -row.normal_mass * mass_scale * (vn + bias) - impulse_scale * old;
    let new = (old + incr).max(0.);
    c.apply(bodies, n * (new - old));
    c.impulse = n * new + tangent;
}

fn friction(bodies: &mut [Body], c: &mut Contact, row: &Row) {
    let [a, b] = c.pair;
    let [ra, rb] = c.arms;
    let n = c.normal;
    let load = n.dot(&c.impulse);
    let tangent_old = c.impulse - n * load;
    let mut tangent = tangent_old;
    let [t1, t2] = row.tangents;
    let rel = bodies[b].speed(rb) - bodies[a].speed(ra);
    let vt = rapier3d::na::Vector2::new(t1.dot(&rel), t2.dot(&rel));
    let l = row.tangent_mass * (-vt);
    let d = t1 * l.x + t2 * l.y;
    c.apply(bodies, d);
    tangent += d;
    let max = c.friction * load;
    if tangent.norm_squared() > max * max {
        // Sliding: kinetic friction acts against the slip velocity (maximum
        // dissipation). Projecting the GS trial onto the cone instead kept a
        // balanced lateral component between corners (internal tangential
        // null space carried by the warm start), which used ~6% of the cone
        // and made a sliding cube slide 15% too fast.
        let slip = rel - n * n.dot(&rel);
        let dir = if slip.norm() > 1e-6 { -slip.normalize() } else { tangent.normalize() };
        let clamped = if max > 0. { dir * max } else { V::zeros() };
        c.apply(bodies, clamped - tangent);
        tangent = clamped;
    }
    c.impulse = n * load + tangent;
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
    fn cube_four_corners_slides_at_analytic_rate() {
        // 8 mm cube (density 1e-6 kg/mm^3 -> 5.12e-4 kg), four corner rows on
        // a static plane, gravity tilted by theta about y.
        for deg in [30f64, 35.] {
            let a = deg.to_radians();
            let g = 9810. * V::new(a.sin(), 0., -a.cos());
            let m = 5.12e-4;
            let i = m * (64. + 64.) / 12.;
            let mut b = [body(0.), Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 1. / m, inverse_inertia: M::identity() / i }];
            let corners = [V::new(4., 4., -4.), V::new(4., -4., -4.), V::new(-4., -4., -4.), V::new(-4., 4., -4.)];
            let mut c: Vec<Contact> = corners.iter().map(|&r| Contact { pair: [0, 1], arms: [V::zeros(), r], normal: V::z(), friction: 0.5, impulse: V::zeros(), bias: 0. }).collect();
            let mut x = 0.;
            let mut z = 0.;
            for _ in 0..250 {
                b[1].velocity += g * 0.002;
                let seps = vec![z; 4];
                // anchors on the plane side follow the body (fixed per step)
                let d = step(&mut b, &mut c, &seps, 0.002, g);
                x += d[1].0.x;
                z += d[1].0.z;
            }
            let expected = 0.5 * 9810. * (a.sin() - 0.5 * a.cos()) * 0.25;
            assert!((x - expected).abs() < 0.02 * expected, "{deg}: x {x} vs {expected}, spin {}", b[1].spin);
        }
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
