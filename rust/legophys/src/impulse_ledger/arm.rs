use super::*;

pub(crate) fn arm_template(index: usize, template: ArmTemplate) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if index >= MAX_RECORDS {
                ledger.dropped_records += 1;
                ledger.body_velocity_impulses_complete = false;
                return;
            }
            ledger.arm_templates.resize_with(index+1, || None);
            if ledger.arm_templates[index].replace(template).is_some() {
                ledger.body_velocity_impulses_complete = false;
                ledger.arm_metadata_misses += 1;
            }
            ledger.arm_rows_registered += 1;
        }
    });
}

fn template(index: usize) -> Option<ArmTemplate> {
    CURRENT.with(|slot| {
        let mut current = slot.borrow_mut();
        let ledger = current.as_mut()?;
        let template = ledger.arm_templates.get(index).and_then(|t| t.clone());
        if template.is_none() {
            ledger.arm_metadata_misses += 1;
            ledger.body_velocity_impulses_complete = false;
        }
        template
    })
}

pub(crate) fn arm_final(index: usize, impulse_ref: V, couple_ref: V) {
    if let Some(t) = template(index) {
        let recorded = pair(t.producer, "solver_final", t.a, t.b, t.point_mm, t.arms_mm,
            t.normal, t.gap_mm, t.speculative, impulse_ref, couple_ref);
        if recorded {
            CURRENT.with(|slot| {
                if let Some(ledger) = slot.borrow_mut().as_mut() { ledger.arm_rows_final_recorded += 1; }
            });
        }
    }
}

/// An arm-row impulse applied to the dynamic body OUTSIDE the solve (velocity stabilization in
/// `integrate`), recorded as its own pair row with the substep's template geometry. Phase
/// "stabilization": its work brackets are the "pre_stabilize"/"post_stabilize" body velocities of the
/// same substep (not the solve's pre_solve/post_solve). Not counted as a final solver row.
pub(crate) fn arm_extra(index: usize, producer: &'static str, impulse_ref: V) {
    if let Some(t) = template(index) {
        pair(producer, "stabilization", t.a, t.b, t.point_mm, t.arms_mm, t.normal, t.gap_mm, t.speculative,
            impulse_ref, V::zeros());
    }
}

pub(crate) fn arm_finish_pass(expected: usize) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            ledger.arm_final_pass_observed = true;
            let (registered, recorded) = (ledger.arm_rows_registered - ledger.pass_base.0, ledger.arm_rows_final_recorded - ledger.pass_base.1);
            if registered != expected || recorded != expected {
                ledger.body_velocity_impulses_complete = false;
                ledger.missing_producers.push("arm_final_expected_row_count_mismatch");
            }
        }
    });
}

pub(crate) fn joint_change(producer: &'static str, a: Option<Endpoint>, b: Option<Endpoint>,
    joint: Option<usize>, delta_q: [f64; 6], delta_dq: [f64; 6], represented_by_pair: bool) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if room(ledger) {
                ledger.joint_changes.push(JointChange { producer, a, b, joint_index: joint,
                    delta_position_rad: delta_q, delta_velocity_rad_s: delta_dq,
                    represented_by_pair_impulse: represented_by_pair, not_a_direct_body_force: true });
            }
        }
    });
}

pub(crate) fn joint_from_row(index: usize, producer: &'static str, delta_q: [f64; 6], delta_dq: [f64; 6]) {
    if let Some(t) = template(index) {
        joint_change(producer, Some(t.a), Some(t.b), None, delta_q, delta_dq, false);
    }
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
