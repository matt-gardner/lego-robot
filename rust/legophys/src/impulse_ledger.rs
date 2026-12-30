//! Opt-in observational records. No values here feed the physical solver.
use crate::V;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

mod arm;
#[cfg(test)]
mod tests;
pub(crate) use arm::{actuation, arm_final, arm_finish_pass, arm_template, joint_change};

const REFERENCE_KG: f64 = crate::arm::coupled::BRICK_KG;
const MAX_RECORDS: usize = 100_000;
static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct Endpoint {
    pub kind: &'static str,
    pub body_id: Option<usize>,
    pub link_id: Option<usize>,
    pub subshape_id: Option<u32>,
    pub subshape_resolution: &'static str,
    pub moment_reference: &'static str,
}
impl Endpoint {
    pub fn body(id: usize, subshape: Option<u32>, compound: bool) -> Self {
        let subshape = subshape.filter(|&s| s != u32::MAX);
        Self {
            kind: if id == 0 { "static" } else { "pile" },
            body_id: Some(id), link_id: None, subshape_id: subshape,
            subshape_resolution: if subshape.is_some() { "producer_id" } else if compound { "unresolved" } else { "root_shape" },
            moment_reference: if id == 0 { "static_pose_origin_at_application" } else { "com_at_application" },
        }
    }
    pub fn arm(link: usize, subshape: Option<u32>, compound: bool) -> Self {
        let mut endpoint = Self::body(0, subshape, compound);
        endpoint.kind = "arm";
        endpoint.body_id = None;
        endpoint.link_id = Some(link);
        endpoint.moment_reference = "link_frame_origin_at_constraint_evaluation";
        endpoint
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ArmTemplate {
    pub producer: &'static str,
    pub a: Endpoint,
    pub b: Endpoint,
    pub point_mm: V,
    pub arms_mm: [V; 2],
    pub normal: V,
    pub gap_mm: f64,
    pub speculative: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct JointChange {
    pub producer: &'static str,
    pub a: Option<Endpoint>,
    pub b: Option<Endpoint>,
    pub joint_index: Option<usize>,
    pub delta_position_rad: [f64; 6],
    pub delta_velocity_rad_s: [f64; 6],
    pub represented_by_pair_impulse: bool,
    pub not_a_direct_body_force: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct Actuation {
    pub controller_time_s: f64,
    pub q_rad: [f64; 6],
    pub dq_before_motor_rad_s: [f64; 6],
    pub motor_generalized_impulse_nms: [f64; 6],
    pub bias_generalized_impulse_nms: [f64; 6],
    pub bias_scope: &'static str,
    pub mass_matrix_row_major_kg_m2: [[f64; 6]; 6],
    pub not_a_direct_body_force: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct PairImpulse {
    pub producer: &'static str,
    pub phase: &'static str,
    pub a: Endpoint,
    pub b: Endpoint,
    pub application_point_world_m: [f64; 3],
    pub moment_reference_a_world_m: [f64; 3],
    pub moment_reference_b_world_m: [f64; 3],
    pub impulse_on_b_world_ns: [f64; 3],
    pub normal_impulse_on_b_world_ns: [f64; 3],
    pub tangent_impulse_on_b_world_ns: [f64; 3],
    pub pure_couple_on_b_world_nms: [f64; 3],
    pub moment_on_a_about_reference_world_nms: [f64; 3],
    pub moment_on_b_about_reference_world_nms: [f64; 3],
    pub normal_world: [f64; 3],
    pub signed_gap_m: f64,
    pub speculative: bool,
    /// Solver substep (0..substeps) whose solve applied this impulse, when the producing step is
    /// substepped and the producer resolves it; None = applied once for the whole tick (or not resolved).
    /// Exact per-row work: J . (v_pre_solve + v_post_solve)/2 of THIS substep (body_velocities).
    pub substep: Option<usize>,
}

/// A dynamic body's COM velocity and world spin at a solver stage boundary. With substep-resolved rows
/// these make per-row work exact: every row of one substep's solve acts between that substep's
/// `pre_solve` and `post_solve` velocities (gravity acts between `pre_gravity` and `pre_solve`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct BodyVelocity {
    pub body_id: usize,
    pub substep: Option<usize>,
    pub stage: &'static str,
    pub velocity_world_mps: [f64; 3],
    pub spin_world_rad_s: [f64; 3],
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct PoseCorrection {
    pub producer: &'static str,
    pub endpoint: Endpoint,
    pub com_translation_world_m: [f64; 3],
    pub rotation_vector_world_rad: [f64; 3],
    pub not_a_force: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct GravityImpulse {
    pub body_id: usize,
    pub impulse_world_ns: [f64; 3],
}

/// What the integrator applied to a body's pose this tick, excluding the
/// pose_corrections: the COM displacement (the sum over substeps of v_s * h when
/// the pile solve substeps, else v * dt) and the rotation vector. Exact PE
/// bookkeeping uses dz = com_displacement.z + sum(pose_corrections.z); with
/// substeps this differs from v_after * dt.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct IntegrationStep {
    pub body_id: usize,
    pub substeps: usize,
    pub com_displacement_world_m: [f64; 3],
    pub rotation_vector_world_rad: [f64; 3],
    pub not_a_force: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize))]
pub(crate) struct Ledger {
    pub schema: &'static str,
    pub instance_id: u64,
    pub epoch: u64,
    pub pre_tick: u64,
    pub post_tick: u64,
    pub dt_s: f64,
    pub dynamic_body_count: usize,
    pub arm_present: bool,
    pub model_only: bool,
    pub hardware_validated: bool,
    pub body_velocity_impulses_complete: bool,
    pub full_arm_momentum_complete: bool,
    pub static_reaction_impulses_complete: bool,
    pub physical_angular_conservation_validated: bool,
    pub unresolved_subshape_endpoints: usize,
    pub dropped_records: usize,
    pub record_capacity: usize,
    pub missing_producers: Vec<&'static str>,
    pub pairs: Vec<PairImpulse>,
    /// Rows of the groups that were left out of this tick because it changes nothing in them (pile/sleep.rs).
    #[cfg_attr(feature = "python", serde(skip_serializing))]
    held: std::sync::Arc<Vec<PairImpulse>>,
    pub pose_corrections: Vec<PoseCorrection>,
    pub gravity: Vec<GravityImpulse>,
    pub integration_steps: Vec<IntegrationStep>,
    /// Substeps of the pile solve this tick (1 = unsubstepped).
    pub substeps: usize,
    pub body_velocities: Vec<BodyVelocity>,
    /// Solve attempts discarded this tick (CC1 redo); their records were rewound, only the kept attempt is here.
    pub discarded_attempts: usize,
    pub joint_changes: Vec<JointChange>,
    pub actuation: Vec<Actuation>,
    pub arm_rows_registered: usize,
    pub arm_rows_final_recorded: usize,
    pub arm_metadata_misses: usize,
    pub arm_final_pass_observed: bool,
    #[cfg_attr(feature = "python", serde(skip_serializing))]
    arm_templates: Vec<Option<ArmTemplate>>,
    #[cfg_attr(feature = "python", serde(skip_serializing))]
    current_substep: Option<usize>,
    #[cfg_attr(feature = "python", serde(skip_serializing))]
    pass_base: (usize, usize),
    /// Substep-resolved detail requested (Observer.substeps): substep row tags, per-substep rows and
    /// body_velocities. Off (default): substepped solves write one tick-total row per contact, as before
    /// substep resolution (the per-tick export is ~4x smaller: accept_068 F1 trace cap).
    #[cfg_attr(feature = "python", serde(skip_serializing))]
    pub substep_detail: bool,
}

#[derive(Debug)]
pub(crate) struct Observer {
    pub enabled: bool,
    pub instance_id: u64,
    pub epoch: u64,
    pub last: Option<Ledger>,
    /// Record substep-resolved detail (opt-in; see Ledger.substep_detail).
    pub substeps: bool,
}
impl Default for Observer {
    fn default() -> Self {
        Self { enabled: false, instance_id: NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed), epoch: 0, last: None, substeps: false }
    }
}
impl Observer {
    pub fn invalidate(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.last = None;
    }
    pub fn configure(&mut self, enabled: bool) {
        self.enabled = enabled;
        self.invalidate();
    }
    pub fn configure_substeps(&mut self, enabled: bool, substeps: bool) {
        self.substeps = substeps;
        self.configure(enabled);
    }
}

thread_local! { static CURRENT: RefCell<Option<Ledger>> = const { RefCell::new(None) }; }

impl Ledger {
    /// All rows. The rows of one body stand in the order in which they were recorded.
    pub fn all_pairs(&self) -> impl Iterator<Item = &PairImpulse> {
        self.held.iter().chain(&self.pairs)
    }
    /// The same ledger with the held rows among its own.
    #[cfg(feature = "python")]
    pub fn complete(&self) -> Self {
        Self { pairs: self.all_pairs().cloned().collect(), held: Default::default(), ..self.clone() }
    }
}

/// Rows of groups that are left out of the current tick.
pub(crate) fn hold(rows: std::sync::Arc<Vec<PairImpulse>>) {
    CURRENT.with(|s| {
        if let Some(l) = s.borrow_mut().as_mut() {
            l.unresolved_subshape_endpoints += rows.iter().flat_map(|r| [&r.a, &r.b]).filter(|e| e.subshape_resolution == "unresolved").count();
            l.held = rows;
        }
    });
}

/// Copies of the current tick's own rows of which `wanted` says so.
pub(crate) fn rows_of(wanted: impl Fn(&PairImpulse) -> bool) -> Vec<PairImpulse> {
    CURRENT.with(|s| s.borrow().as_ref().map_or(Vec::new(), |l| l.pairs.iter().filter(|r| wanted(r)).cloned().collect()))
}

pub(crate) fn active() -> bool { CURRENT.with(|s| s.borrow().is_some()) }

/// A capture is active AND it requested substep-resolved detail.
pub(crate) fn substep_detail() -> bool { CURRENT.with(|s| s.borrow().as_ref().is_some_and(|l| l.substep_detail)) }

pub(crate) struct Capture {
    previous: Option<Ledger>,
    finished: bool,
}
impl Capture {
    pub fn begin(observer: &Observer, pre_tick: u64, dt: f64, bodies: usize, arm: bool) -> Self {
        let mut ledger = Ledger {
            schema: "legophys-impulse-ledger-prototype-v1", instance_id: observer.instance_id,
            epoch: observer.epoch, pre_tick, post_tick: pre_tick+1, dt_s: dt,
            dynamic_body_count: bodies, arm_present: arm, model_only: true, hardware_validated: false,
            body_velocity_impulses_complete: true, full_arm_momentum_complete: false,
            static_reaction_impulses_complete: !arm, physical_angular_conservation_validated: false,
            unresolved_subshape_endpoints: 0, dropped_records: 0, record_capacity: MAX_RECORDS,
            missing_producers: if arm { vec!["arm_bias_gravity_coriolis_decomposition_not_exported"] } else { vec![] },
            pairs: Vec::new(), held: Default::default(), pose_corrections: Vec::new(), gravity: Vec::new(), integration_steps: Vec::new(),
            substeps: 1, body_velocities: Vec::new(), discarded_attempts: 0,
            joint_changes: Vec::new(), actuation: Vec::new(), arm_rows_registered: 0,
            arm_rows_final_recorded: 0, arm_metadata_misses: 0, arm_final_pass_observed: false,
            arm_templates: Vec::new(), current_substep: None, pass_base: (0, 0), substep_detail: observer.substeps,
        };
        let previous = CURRENT.with(|s| s.borrow_mut().take());
        if previous.is_some() {
            ledger.body_velocity_impulses_complete = false;
            ledger.static_reaction_impulses_complete = false;
            ledger.missing_producers.push("nested_capture_context");
        }
        CURRENT.with(|s| *s.borrow_mut() = Some(ledger));
        Self { previous, finished: false }
    }
    pub fn finish(mut self) -> Ledger {
        let mut ledger = CURRENT.with(|s| s.borrow_mut().take()).expect("owned capture context");
        if (ledger.arm_present && !ledger.arm_final_pass_observed) || ledger.arm_rows_registered != ledger.arm_rows_final_recorded {
            ledger.body_velocity_impulses_complete = false;
            ledger.missing_producers.push("arm_final_row_count_mismatch");
        }
        ledger.arm_templates = Vec::new();
        CURRENT.with(|s| *s.borrow_mut() = self.previous.take());
        self.finished = true;
        ledger
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        if !self.finished { CURRENT.with(|s| *s.borrow_mut() = self.previous.take()); }
    }
}

fn room(ledger: &mut Ledger) -> bool {
    if ledger.pairs.len()+ledger.pose_corrections.len()+ledger.gravity.len()+ledger.integration_steps.len()+ledger.body_velocities.len()+ledger.joint_changes.len()+ledger.actuation.len() < MAX_RECORDS { true }
    else {
        ledger.dropped_records += 1;
        ledger.body_velocity_impulses_complete = false;
        ledger.static_reaction_impulses_complete = false;
        false
    }
}

pub(crate) fn gravity(bodies: &[crate::Body], acceleration_mm_s2: V, dt: f64) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            for (id, body) in bodies.iter().enumerate().skip(1) {
                if room(ledger) {
                    ledger.gravity.push(GravityImpulse { body_id: id,
                        impulse_world_ns: (acceleration_mm_s2*(dt*REFERENCE_KG*0.001/body.inverse_mass)).into() });
                }
            }
        }
    });
}

/// Record counts at a point of the tick, for rewinding a discarded solve attempt (CC1 redo).
#[derive(Clone, Debug)]
pub(crate) struct Mark {
    lens: [usize; 7],
    counters: (usize, usize, usize, usize, bool, usize, usize, Option<usize>, (usize, usize)),
}

/// Mark the current ledger state (None when no capture is active).
pub(crate) fn mark() -> Option<Mark> {
    CURRENT.with(|slot| slot.borrow().as_ref().map(|l| Mark {
        lens: [l.pairs.len(), l.pose_corrections.len(), l.gravity.len(), l.integration_steps.len(),
               l.body_velocities.len(), l.joint_changes.len(), l.actuation.len()],
        counters: (l.arm_rows_registered, l.arm_rows_final_recorded, l.arm_metadata_misses, l.unresolved_subshape_endpoints,
                   l.arm_final_pass_observed, l.missing_producers.len(), l.substeps, l.current_substep, l.pass_base),
    }))
}

/// Discard everything recorded since `mark`: the attempt it covered was thrown away (its poses, velocities, warm
/// starts and arm state restored), so its rows never acted. Counts the discarded attempt in `discarded_attempts`.
pub(crate) fn rewind(mark: &Option<Mark>) {
    let Some(m) = mark else { return };
    CURRENT.with(|slot| {
        if let Some(l) = slot.borrow_mut().as_mut() {
            l.pairs.truncate(m.lens[0]); l.pose_corrections.truncate(m.lens[1]); l.gravity.truncate(m.lens[2]);
            l.integration_steps.truncate(m.lens[3]); l.body_velocities.truncate(m.lens[4]);
            l.joint_changes.truncate(m.lens[5]); l.actuation.truncate(m.lens[6]);
            let c = &m.counters;
            l.arm_rows_registered = c.0; l.arm_rows_final_recorded = c.1; l.arm_metadata_misses = c.2;
            l.unresolved_subshape_endpoints = c.3; l.arm_final_pass_observed = c.4; l.missing_producers.truncate(c.5);
            l.substeps = c.6; l.current_substep = c.7; l.pass_base = c.8;
            l.arm_templates.clear();
            l.discarded_attempts += 1;
        }
    });
}

pub(crate) fn pair(producer: &'static str, phase: &'static str, a: Endpoint, b: Endpoint,
    point_mm: V, arms_mm: [V; 2], normal: V, gap_mm: f64, speculative: bool,
    impulse_ref: V, pure_couple_ref: V) -> bool {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if !room(ledger) { return false; }
            ledger.unresolved_subshape_endpoints += usize::from(a.subshape_resolution == "unresolved")+usize::from(b.subshape_resolution == "unresolved");
            let impulse = impulse_ref*(REFERENCE_KG*0.001);
            let normal_j = normal*normal.dot(&impulse);
            let couple = pure_couple_ref*(REFERENCE_KG*1e-6);
            ledger.pairs.push(PairImpulse {
                producer, phase, a, b, application_point_world_m: (point_mm*0.001).into(),
                moment_reference_a_world_m: ((point_mm-arms_mm[0])*0.001).into(),
                moment_reference_b_world_m: ((point_mm-arms_mm[1])*0.001).into(),
                impulse_on_b_world_ns: impulse.into(), normal_impulse_on_b_world_ns: normal_j.into(),
                tangent_impulse_on_b_world_ns: (impulse-normal_j).into(), pure_couple_on_b_world_nms: couple.into(),
                moment_on_a_about_reference_world_nms: (-arms_mm[0].cross(&impulse_ref)*(REFERENCE_KG*1e-6)-couple).into(),
                moment_on_b_about_reference_world_nms: (arms_mm[1].cross(&impulse_ref)*(REFERENCE_KG*1e-6)+couple).into(),
                normal_world: normal.into(), signed_gap_m: gap_mm*0.001, speculative,
                substep: if ledger.substep_detail { ledger.current_substep } else { None },
            });
            true
        } else { false }
    })
}

/// Start solver substep `s` of `k` (None: leave substep scope). Rows recorded until the next call are
/// tagged with it; the arm's per-substep row templates and final-pass counts start afresh (the arm
/// registers and finalises its rows once per substep solve).
pub(crate) fn substep_begin(s: Option<usize>, k: usize) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            ledger.substeps = k;
            ledger.current_substep = s;
            if s.is_some() {
                ledger.arm_templates.clear();
                ledger.pass_base = (ledger.arm_rows_registered, ledger.arm_rows_final_recorded);
            }
        }
    });
}

/// Tag subsequent rows with substep `s` without touching the arm bookkeeping (pile write-back of
/// rows solved earlier in the substep loop).
pub(crate) fn row_substep(s: Option<usize>) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() { ledger.current_substep = s; }
    });
}

/// Record every dynamic body's velocity (+ `offset_mm_s`, e.g. to undo gravity already applied) and
/// spin at a stage boundary of the current substep.
pub(crate) fn velocities(stage: &'static str, bodies: &[crate::Body], offset_mm_s: V) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut().filter(|l| l.substep_detail) {
            for (id, body) in bodies.iter().enumerate().skip(1) {
                if room(ledger) {
                    ledger.body_velocities.push(BodyVelocity { body_id: id, substep: ledger.current_substep, stage,
                        velocity_world_mps: ((body.velocity+offset_mm_s)*0.001).into(), spin_world_rad_s: body.spin.into() });
                }
            }
        }
    });
}

pub(crate) fn pose(producer: &'static str, endpoint: Endpoint, translation_mm: V, rotation_rad: V) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if room(ledger) {
                ledger.pose_corrections.push(PoseCorrection { producer, endpoint,
                    com_translation_world_m: (translation_mm*0.001).into(),
                    rotation_vector_world_rad: rotation_rad.into(), not_a_force: true });
            }
        }
    });
}

pub(crate) fn integration(body_id: usize, substeps: usize, displacement_mm: V, rotation_rad: V) {
    CURRENT.with(|slot| {
        if let Some(ledger) = slot.borrow_mut().as_mut() {
            if room(ledger) {
                ledger.integration_steps.push(IntegrationStep { body_id, substeps,
                    com_displacement_world_m: (displacement_mm*0.001).into(),
                    rotation_vector_world_rad: rotation_rad.into(), not_a_force: true });
            }
        }
    });
}
