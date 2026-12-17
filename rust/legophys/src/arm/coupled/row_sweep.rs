//! Shared original row arithmetic, moved from Robot without new laws/order.
//! Both Robot::sweep and the numeric-only reproduction call this SAME core.
use super::*;

/// Arm-row rolling-resistance length in scene mm: the part model's
/// rolling::NOMINAL_M (10 um), one shared constant. The former 0.5 mm had no
/// documented source (MJCF's default rolling length is 0.1 mm) and, being
/// larger than a part's COM offset from a finger edge (s73: 0.23-0.35 mm),
/// held parts on knife edges. LEGOPHYS_ARM_ROLL_LEGACY=1 restores 0.5 mm.
pub(super) fn roll_mm() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| if crate::env_on("LEGOPHYS_ARM_ROLL_LEGACY") { 0.5 } else { crate::rolling::NOMINAL_M * 1000. })
}

// Equal and opposite impulses along the line joining two witnesses
// exert zero wrench on the brick. Only the arm contributes compliance.
fn squeeze(rows:&mut[Row],dq:&mut Q,legacy:bool)->f64{
    let mut residual = 0f64;
    for j in 1..rows.len() {
        let (before, after) = rows.split_at_mut(j);
        let b = &mut after[0];
        if b.slot.0 != 5 || b.slot.1 == 0 || !touching(b, legacy) {
            continue;
        }
        for a in before {
            if a.slot.0 != 4 || a.slot.1 != b.slot.1 || !touching(a, legacy) {
                continue;
            }
            let Some(axis) = (b.arm - a.arm).try_normalize(1e-9) else {
                continue;
            };
            let na = a.normal.dot(&axis);
            let nb = -b.normal.dot(&axis);
            if na < std::f64::consts::FRAC_1_SQRT_2 || nb < std::f64::consts::FRAC_1_SQRT_2 {
                continue;
            }
            let jac = (a.jac - b.jac).transpose() * axis;
            let response = (a.response - b.response).transpose() * axis;
            let k = jac.dot(&response);
            if k <= 1e-14 {
                continue;
            }
            let mut delta = jac.dot(dq) / k;
            if delta < 0. {
                for row in [&*a, &*b] {
                    let n = row.normal;
                    let load = row.impulse.dot(&n);
                    let slack = load - (row.impulse - n * load).norm();
                    delta = delta.max(-slack.max(0.) / std::f64::consts::SQRT_2);
                }
            }
            a.impulse += axis * delta;
            b.impulse -= axis * delta;
            *dq -= response * delta;
            residual = residual.max(delta * delta);
        }
    }
    residual
}

pub(super) fn sweep(rows:&mut[Row],dq:&mut Q,bodies:&mut[Body],paired:bool,legacy:bool)->f64{
    fn exact_tangent() -> bool {
        static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *S.get_or_init(|| std::env::var("LEGOPHYS_ARM_EXACT_TANGENT").ok().as_deref() == Some("1"))
    }
    let mut residual = 0f64;
    // A speculative row has no admissible tangent, so the existing
    // zero-brick-wrench squeeze direction is unavailable. Solve its two
    // normal laws together instead of leaving their soft squeeze mode to
    // scalar Gauss-Seidel. Same rows/laws/tolerance/outer sweep budgets.
    // (Touching pairs: extending the block to them removed the m13 close jitter but dropped the brick in transport
    // on release-ensemble member 1, so they stay on scalar GS until that is understood.)
    for j in 1..rows.len() {
        if !normal_block::enabled() { break; }
        let (before, after) = rows.split_at_mut(j);
        let b = &mut after[0];
        if b.slot.0 != 5 || b.slot.1 == 0 { continue; }
        for a in before {
            if a.slot.0 != 4 || a.slot.1 != b.slot.1
                || (touching(a, legacy) && touching(b, legacy)) {
                continue;
            }
            residual = residual.max(normal_block::pair(a,b,&mut bodies[b.slot.1],dq));
        }
    }
    if paired {
        residual = squeeze(rows,dq,legacy);
    }
    let unified = !legacy && !arm_speculative_cliff();
    for r in rows.iter_mut() {
        let unified = unified && !(unified_part() & 16 != 0 && r.slot.1 == 0);
        let b = &mut bodies[r.slot.1];
        let v = b.speed(r.arm) - r.jac * *dq;
        let n = r.normal;
        let kn = n.dot(&(r.k * n));
        let old = r.impulse.dot(&n);
        let load = (old - (v.dot(&n) + r.approach_speed) / kn).max(0.);
        let trial = if exact_tangent() {
            // EXPERIMENT LEGOPHYS_ARM_EXACT_TANGENT=1: exact 2x2 tangent-plane
            // effective mass (as the pile solver since 0.6.x) instead of the
            // isotropic 1/(tr K - kn) step, which under-corrects anisotropic
            // coupled-arm K so sticking rows keep slipping.
            let slip = v + r.k * n * (load - old);
            let t1 = if n.x.abs() < 0.9 { n.cross(&V::x()) } else { n.cross(&V::y()) }.normalize();
            let t2 = n.cross(&t1);
            let (k11, k12, k22) = (t1.dot(&(r.k * t1)), t1.dot(&(r.k * t2)), t2.dot(&(r.k * t2)));
            let det = k11 * k22 - k12 * k12;
            let (s1, s2) = (t1.dot(&slip), t2.dot(&slip));
            if det > 0. {
                let d1 = -(k22 * s1 - k12 * s2) / det;
                let d2 = -(k11 * s2 - k12 * s1) / det;
                r.impulse + n * (load - old) + t1 * d1 + t2 * d2
            } else {
                r.impulse - (v + r.k * n * (load - old)) / (r.k.trace() - kn)
            }
        } else {
            r.impulse - (v + r.k * n * (load - old)) / (r.k.trace() - kn)
        };
        let tangent = trial - n * n.dot(&trial);
        let next = n * load
            + if r.approach_speed > 0. && (!unified || (unified_part() & 2 != 0 && r.gap > 0.005)) {
                V::zeros()
            } else {
                tangent.cap_magnitude(r.mu * load)
            };
        let delta = next - r.impulse;
        b.apply(r.arm, delta);
        *dq -= r.response.transpose() * delta;
        r.impulse = next;
        residual = residual.max(delta.norm_squared());
        if !legacy && ((unified && !(unified_part() & 4 != 0 && r.gap > 0.005)) || r.approach_speed == 0.) && r.slot.0 >= 4 && r.slot.1 != 0 {
            // MJCF condim=6: torsion and rolling radii in millimetres.
            let response = b.inverse_inertia + r.angular * r.spin_response.transpose();
            let spin = b.spin - r.angular * *dq;
            let trial = r.torque - spin / response.trace();
            let axial = trial.dot(&n);
            let next = n * axial.clamp(-5. * load, 5. * load)
                + (trial - n * axial).cap_magnitude(roll_mm() * load);
            #[cfg(test)]
            let next = if normal_block::enabled() && angular_block::enabled() {
                angular_block::update(r,b,*dq,load).unwrap_or(next)
            } else { next };
            let change = next - r.torque;
            b.spin += b.inverse_inertia * change;
            *dq -= r.spin_response.transpose() * change;
            r.torque = next;
            residual = residual.max(change.norm_squared());
        }
    }
    residual
}
