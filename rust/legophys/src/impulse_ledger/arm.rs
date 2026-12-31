use super::*;

/// The arm has taken its part of the tick: its records are complete.
pub(crate) fn arm_finish_pass() {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            ledger.arm_final_pass_observed = true;
        }
    });
}

pub(crate) fn joint_change(producer: &'static str, joint: Option<usize>, delta_q: [f64; 6], delta_dq: [f64; 6]) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if room(ledger) {
                ledger.joint_changes.push(JointChange { producer, joint_index: joint,
                    delta_position_rad: delta_q, delta_velocity_rad_s: delta_dq, not_a_direct_body_force: true });
            }
        }
    });
}

pub(crate) fn actuation(controller_time: f64, dt: f64, q: [f64; 6], dq: [f64; 6],
    motor: [f64; 6], bias: [f64; 6], mass: [[f64; 6]; 6]) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if room(ledger) {
                ledger.actuation.push(Actuation { controller_time_s: controller_time, q_rad: q,
                    dq_before_motor_rad_s: dq, motor_generalized_impulse_nms: motor.map(|v| v*dt),
                    bias_generalized_impulse_nms: bias.map(|v| v*dt),
                    bias_scope: "native_aggregate_bias_gravity_coriolis_and_velocity_terms_not_decomposed",
                    mass_matrix_row_major_kg_m2: mass, not_a_direct_body_force: true });
            }
        }
    });
}
