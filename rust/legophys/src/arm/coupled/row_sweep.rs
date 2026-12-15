//! Shared original row arithmetic, moved from Robot without new laws/order.
//! Both Robot::sweep and the numeric-only reproduction call this SAME core.
use super::*;

// Equal and opposite impulses along the line joining two witnesses
// exert zero wrench on the brick. Only the arm contributes compliance.
fn squeeze(rows:&mut[Row],dq:&mut Q)->f64{
    let mut residual = 0f64;
    for j in 1..rows.len() {
        let (before, after) = rows.split_at_mut(j);
        let b = &mut after[0];
        if b.slot.0 != 5 || b.slot.1 == 0 || b.approach_speed != 0. {
            continue;
        }
        for a in before {
            if a.slot.0 != 4 || a.slot.1 != b.slot.1 || a.approach_speed != 0. {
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
    let mut residual = 0f64;
    // A speculative row has no admissible tangent, so the existing
    // zero-brick-wrench squeeze direction is unavailable. Solve its two
    // normal laws together instead of leaving their soft squeeze mode to
    // scalar Gauss-Seidel. Same rows/laws/tolerance/outer sweep budgets.
    for j in 1..rows.len() {
        if !normal_block::enabled() { break; }
        let (before, after) = rows.split_at_mut(j);
        let b = &mut after[0];
        if b.slot.0 != 5 || b.slot.1 == 0 { continue; }
        for a in before {
            if a.slot.0 != 4 || a.slot.1 != b.slot.1
                || (a.approach_speed == 0. && b.approach_speed == 0.) {
                continue;
            }
            residual = residual.max(normal_block::pair(a,b,&mut bodies[b.slot.1],dq));
        }
    }
    if paired {
        residual = squeeze(rows,dq);
    }
    for r in rows.iter_mut() {
        let b = &mut bodies[r.slot.1];
        let v = b.speed(r.arm) - r.jac * *dq;
        let n = r.normal;
        let kn = n.dot(&(r.k * n));
        let old = r.impulse.dot(&n);
        let load = (old - (v.dot(&n) + r.approach_speed) / kn).max(0.);
        let trial = r.impulse - (v + r.k * n * (load - old)) / (r.k.trace() - kn);
        let tangent = trial - n * n.dot(&trial);
        let next = n * load
            + if r.approach_speed > 0. {
                V::zeros()
            } else {
                tangent.cap_magnitude(load)
            };
        let delta = next - r.impulse;
        b.apply(r.arm, delta);
        *dq -= r.response.transpose() * delta;
        r.impulse = next;
        residual = residual.max(delta.norm_squared());
        if !legacy && r.approach_speed == 0. && r.slot.0 >= 4 && r.slot.1 != 0 {
            // MJCF condim=6: torsion and rolling radii in millimetres.
            let response = b.inverse_inertia + r.angular * r.spin_response.transpose();
            let spin = b.spin - r.angular * *dq;
            let trial = r.torque - spin / response.trace();
            let axial = trial.dot(&n);
            let next = n * axial.clamp(-5. * load, 5. * load)
                + (trial - n * axial).cap_magnitude(0.5 * load);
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
