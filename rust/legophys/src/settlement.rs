//! Opt-in sampled-pose motion evidence. Never changes dynamics or sleeps bodies.
use std::collections::VecDeque;

pub(crate) fn collision_radius(shape: &rapier3d::parry::shape::SharedShape) -> f64 {
    let aabb = shape.compute_local_aabb();
    // The corner of this origin-centred box encloses the *transformed*
    // compound, not just its individual local child shapes.
    aabb.mins
        .coords
        .abs()
        .sup(&aabb.maxs.coords.abs())
        .cast::<f64>()
        .norm()
        * 0.001
        + 1e-9
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub struct Config {
    pub window_s: f64,
    pub max_motion_m: f64,
    pub dt: f64,
    pub required_ticks: usize,
}

#[derive(Clone, Debug)]
pub struct BodySpec {
    pub kind: &'static str,
    pub id: usize,
    pub name: String,
    /// Conservative distance of collision geometry from the observed origin.
    pub radius_m: f64,
}

#[derive(Clone, Debug)]
pub struct State {
    /// Body/link frame origin in world metres and wxyz quaternion.
    pub pose: [f64; 7],
    /// Signed physical linear and angular velocities, checked for finiteness.
    pub velocity: [f64; 6],
}
impl State {
    fn finite(&self) -> bool {
        let norm2: f64 = self.pose[3..].iter().map(|x| x * x).sum();
        self.pose
            .iter()
            .chain(&self.velocity)
            .all(|x| x.is_finite())
            && (norm2 - 1.).abs() < 1e-6
    }
}

#[derive(Clone, Debug)]
struct Edge {
    /// Poses at the start of this tick; current pose is in Monitor::previous.
    poses: Vec<[f64; 7]>,
    /// Translation path increment (m), angular path increment (rad).
    motion: Vec<[f64; 2]>,
    finite: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Criterion {
    Path,
    Envelope,
}

/// Component ranges bound every pair of translations and sign-aligned
/// quaternion chords. Rebuilt from the active window, including both ends.
struct Envelope {
    anchor: [f64; 4],
    min: [f64; 7],
    max: [f64; 7],
    seen: bool,
}
impl Envelope {
    fn new(anchor: [f64; 7]) -> Self {
        let mut q = [1., 0., 0., 0.];
        if anchor[3..].iter().all(|x| x.is_finite()) {
            q.copy_from_slice(&anchor[3..]);
        }
        Self {
            anchor: q,
            min: [f64::INFINITY; 7],
            max: [f64::NEG_INFINITY; 7],
            seen: false,
        }
    }
    fn observe(&mut self, mut pose: [f64; 7]) {
        if !pose.iter().all(|x| x.is_finite()) {
            return;
        }
        let norm = pose[3..].iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 0. || !norm.is_finite() {
            return;
        }
        let sign = if pose[3..]
            .iter()
            .zip(&self.anchor)
            .map(|(a, b)| a * b)
            .sum::<f64>()
            < 0.
        {
            -1.
        } else {
            1.
        };
        for q in &mut pose[3..] {
            *q *= sign / norm;
        }
        for (i, x) in pose.into_iter().enumerate() {
            self.min[i] = self.min[i].min(x);
            self.max[i] = self.max[i].max(x);
        }
        self.seen = true;
    }
    fn bounds(&self, radius: f64) -> (f64, f64, f64) {
        if !self.seen {
            return (0., 0., 0.);
        }
        let translation = (0..3)
            .map(|i| (self.max[i] - self.min[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let chord = (3..7)
            .map(|i| (self.max[i] - self.min[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let angular = (4. * (chord * 0.5).clamp(0., 1.).asin()).min(std::f64::consts::PI);
        (translation, angular, translation + radius * angular)
    }
}

#[derive(Debug)]
pub struct BodyReport {
    pub spec: BodySpec,
    pub finite: bool,
    pub translation_path_m: f64,
    pub rotation_path_rad: f64,
    pub motion_bound_m: f64,
    pub path_bound_m: f64,
    pub translation_envelope_m: f64,
    pub rotation_envelope_rad: f64,
    pub envelope_bound_m: f64,
}

#[derive(Debug)]
pub struct Report {
    pub settled: bool,
    pub status: &'static str,
    pub criterion: Criterion,
    pub path_status: &'static str,
    pub envelope_status: &'static str,
    pub worst_path_index: Option<usize>,
    pub worst_envelope_index: Option<usize>,
    pub complete: bool,
    pub finite: bool,
    pub epoch: u64,
    pub invalidation: String,
    pub start_tick: u64,
    pub end_tick: u64,
    pub observed_ticks: usize,
    pub config: Option<Config>,
    pub bodies: Vec<BodyReport>,
    pub worst_index: Option<usize>,
}

#[derive(Default)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub struct Monitor {
    pub config: Option<Config>,
    // Only configuration travels in snapshots. Evidence belongs to this epoch.
    #[cfg_attr(feature = "python", serde(skip))]
    epoch: u64,
    #[cfg_attr(feature = "python", serde(skip))]
    invalidation: String,
    #[cfg_attr(feature = "python", serde(skip))]
    specs: Vec<BodySpec>,
    #[cfg_attr(feature = "python", serde(skip))]
    previous: Vec<State>,
    #[cfg_attr(feature = "python", serde(skip))]
    history: VecDeque<Edge>,
    #[cfg_attr(feature = "python", serde(skip))]
    tick: u64,
}

impl Monitor {
    pub fn enabled(&self) -> bool {
        self.config.is_some()
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn set_epoch_floor(&mut self, epoch: u64) {
        self.epoch = self.epoch.max(epoch);
    }
    pub fn configure(
        &mut self,
        window_s: f64,
        max_motion_m: f64,
        dt: f64,
        tick: u64,
        specs: Vec<BodySpec>,
        states: Vec<State>,
    ) -> Result<(), String> {
        if !window_s.is_finite()
            || window_s <= 0.
            || !max_motion_m.is_finite()
            || max_motion_m < 0.
            || !dt.is_finite()
            || dt <= 0.
        {
            return Err(
                "window_s and dt must be finite and positive; max_motion_m finite and nonnegative"
                    .into(),
            );
        }
        // Round up: never award a shorter observation than the requested window.
        let ticks = (window_s / dt).ceil().max(1.);
        if ticks > 1_000_000. || ticks * specs.len().max(1) as f64 > 5_000_000. {
            return Err("settlement window exceeds the bounded sample budget".into());
        }
        if specs.len() != states.len()
            || specs
                .iter()
                .any(|b| !b.radius_m.is_finite() || b.radius_m < 0.)
        {
            return Err("invalid settlement body specification".into());
        }
        self.config = Some(Config {
            window_s,
            max_motion_m,
            dt,
            required_ticks: ticks as usize,
        });
        self.restart(tick, specs, states, "configured");
        Ok(())
    }
    pub fn restart(&mut self, tick: u64, specs: Vec<BodySpec>, states: Vec<State>, reason: &str) {
        self.epoch = self.epoch.saturating_add(1);
        self.invalidation = reason.into();
        self.tick = tick;
        self.specs = specs;
        self.previous = states;
        self.history.clear();
    }
    pub fn observe(&mut self, tick: u64, states: Vec<State>) {
        let Some(config) = &self.config else {
            return;
        };
        if config
            .required_ticks
            .saturating_mul(self.specs.len().max(1))
            > 5_000_000
        {
            self.history.clear();
            self.previous = states;
            self.tick = tick;
            return;
        }
        if tick != self.tick.saturating_add(1)
            || states.len() != self.previous.len()
            || states.len() != self.specs.len()
        {
            // Missing samples cannot be treated as a quiet interval.
            let specs = self.specs.clone();
            self.restart(tick, specs, states, "sample_discontinuity");
            return;
        }
        let mut finite = true;
        let motion = self
            .previous
            .iter()
            .zip(&states)
            .map(|(a, b)| {
                if !a.finite() || !b.finite() {
                    finite = false;
                    return [f64::NAN, f64::NAN];
                }
                let translation = (0..3)
                    .map(|i| (b.pose[i] - a.pose[i]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                // Chord formula is stable for tiny rotations and invariant to q -> -q.
                let minus = (3..7).map(|i| (b.pose[i] - a.pose[i]).powi(2)).sum::<f64>();
                let plus = (3..7).map(|i| (b.pose[i] + a.pose[i]).powi(2)).sum::<f64>();
                let angle = 4. * (minus.min(plus).sqrt() * 0.5).clamp(0., 1.).asin();
                if !translation.is_finite() || !angle.is_finite() {
                    finite = false;
                }
                [translation, angle]
            })
            .collect();
        let poses = self.previous.iter().map(|s| s.pose).collect();
        self.history.push_back(Edge {
            poses,
            motion,
            finite,
        });
        while self.history.len() > config.required_ticks {
            self.history.pop_front();
        }
        self.previous = states;
        self.tick = tick;
    }
    pub fn report(&self) -> Report {
        self.report_for(Criterion::Path)
    }
    pub fn report_for(&self, criterion: Criterion) -> Report {
        let mut bodies: Vec<_> = self
            .specs
            .iter()
            .enumerate()
            .map(|(i, spec)| BodyReport {
                spec: spec.clone(),
                finite: self.previous.get(i).is_some_and(State::finite),
                translation_path_m: 0.,
                rotation_path_rad: 0.,
                motion_bound_m: 0.,
                path_bound_m: 0.,
                translation_envelope_m: 0.,
                rotation_envelope_rad: 0.,
                envelope_bound_m: 0.,
            })
            .collect();
        // Sum the actual active window on demand; don't accumulate subtraction
        // cancellation from an arbitrarily long simulation into a quiet window.
        for edge in &self.history {
            for (body, d) in bodies.iter_mut().zip(&edge.motion) {
                if d.iter().all(|v| v.is_finite()) {
                    body.translation_path_m += d[0];
                    body.rotation_path_rad += d[1];
                } else {
                    body.finite = false;
                }
            }
        }
        let finite =
            self.previous.iter().all(State::finite) && self.history.iter().all(|e| e.finite);
        for (i, body) in bodies.iter_mut().enumerate() {
            body.path_bound_m =
                body.translation_path_m + body.spec.radius_m * body.rotation_path_rad;
            // N edges represent N+1 poses. Anchor all quaternion signs to the
            // oldest active pose, not a possibly evicted historical sample.
            let anchor = self
                .history
                .front()
                .and_then(|e| e.poses.get(i))
                .or_else(|| self.previous.get(i).map(|s| &s.pose));
            if let Some(&anchor) = anchor {
                let mut envelope = Envelope::new(anchor);
                for edge in &self.history {
                    if let Some(&pose) = edge.poses.get(i) {
                        envelope.observe(pose);
                    }
                }
                if let Some(s) = self.previous.get(i) {
                    envelope.observe(s.pose);
                }
                (
                    body.translation_envelope_m,
                    body.rotation_envelope_rad,
                    body.envelope_bound_m,
                ) = envelope.bounds(body.spec.radius_m);
            }
            body.motion_bound_m = match criterion {
                Criterion::Path => body.path_bound_m,
                Criterion::Envelope => body.envelope_bound_m,
            };
        }
        let finite = finite
            && bodies
                .iter()
                .all(|b| b.finite && b.path_bound_m.is_finite() && b.envelope_bound_m.is_finite());
        let worst_index = bodies
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.motion_bound_m.total_cmp(&b.1.motion_bound_m))
            .map(|(i, _)| i);
        let complete = self
            .config
            .as_ref()
            .is_some_and(|c| self.history.len() >= c.required_ticks);
        let status = if self.config.is_none() {
            "disabled"
        } else if self
            .config
            .as_ref()
            .unwrap()
            .required_ticks
            .saturating_mul(bodies.len().max(1))
            > 5_000_000
        {
            "capacity_exceeded"
        } else if bodies.is_empty() {
            "empty_world"
        } else if !finite {
            "nonfinite_state"
        } else if !complete {
            "insufficient_time"
        } else {
            "settled"
        };
        let metric_status = |envelope: bool| {
            if status != "settled" {
                return status;
            }
            if bodies.iter().any(|b| {
                (if envelope {
                    b.envelope_bound_m
                } else {
                    b.path_bound_m
                }) > self.config.as_ref().unwrap().max_motion_m
            }) {
                "motion_exceeded"
            } else {
                "settled"
            }
        };
        let path_status = metric_status(false);
        let envelope_status = metric_status(true);
        let status = match criterion {
            Criterion::Path => path_status,
            Criterion::Envelope => envelope_status,
        };
        let worst_path_index = bodies
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.path_bound_m.total_cmp(&b.1.path_bound_m))
            .map(|(i, _)| i);
        let worst_envelope_index = bodies
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.envelope_bound_m.total_cmp(&b.1.envelope_bound_m))
            .map(|(i, _)| i);
        Report {
            settled: status == "settled",
            status,
            criterion,
            path_status,
            envelope_status,
            worst_path_index,
            worst_envelope_index,
            complete,
            finite,
            epoch: self.epoch,
            invalidation: self.invalidation.clone(),
            start_tick: self.tick.saturating_sub(self.history.len() as u64),
            end_tick: self.tick,
            observed_ticks: self.history.len(),
            config: self.config.clone(),
            bodies,
            worst_index,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state(x: f64, angle: f64) -> State {
        State {
            pose: [x, 0., 0., (angle / 2.).cos(), 0., 0., (angle / 2.).sin()],
            velocity: [0.; 6],
        }
    }
    fn spec(id: usize) -> BodySpec {
        BodySpec {
            kind: "body",
            id,
            name: format!("body_{id}"),
            radius_m: 0.02,
        }
    }
    fn monitor() -> Monitor {
        let mut m = Monitor::default();
        m.configure(
            1.,
            0.0001,
            0.1,
            0,
            vec![spec(1), spec(2)],
            vec![state(0., 0.); 2],
        )
        .unwrap();
        m
    }
    #[test]
    fn radius_bounds_transformed_compound_children() {
        use rapier3d::{
            na::{Isometry3, Point3, Vector3},
            parry::shape::SharedShape,
        };
        let transform = Isometry3::new(Vector3::new(73., -31., 19.), Vector3::new(0.7, -0.3, 0.9));
        let shape = SharedShape::compound(vec![
            (Isometry3::identity(), SharedShape::cuboid(1., 2., 3.)),
            (transform, SharedShape::cuboid(5., 8., 13.)),
        ]);
        let radius = collision_radius(&shape);
        assert!(radius > 0.08); // Includes the offset fixed child/payload.
        for x in [-5., 5.] {
            for y in [-8., 8.] {
                for z in [-13., 13.] {
                    let p = transform * Point3::new(x, y, z);
                    assert!(p.coords.norm() as f64 * 0.001 <= radius);
                }
            }
        }
    }
    #[test]
    fn full_window_and_every_body_required() {
        let mut m = monitor();
        for tick in 1..10 {
            m.observe(tick, vec![state(0., 0.); 2]);
        }
        assert_eq!(m.report().status, "insufficient_time");
        m.observe(10, vec![state(0., 0.), state(0.0002, 0.)]);
        let report = m.report();
        assert_eq!(report.status, "motion_exceeded");
        assert_eq!(report.bodies[report.worst_index.unwrap()].spec.id, 2);
        for tick in 11..=20 {
            m.observe(tick, vec![state(0., 0.), state(0.0002, 0.)]);
        }
        assert!(m.report().settled);
    }
    #[test]
    fn slow_creep_and_return_path_cannot_hide() {
        let mut m = monitor();
        for tick in 1..=10 {
            m.observe(tick, vec![state(tick as f64 * 0.000011, 0.), state(0., 0.)]);
        }
        assert_eq!(m.report().status, "motion_exceeded");
        let mut m = monitor();
        for tick in 1..=10 {
            m.observe(
                tick,
                vec![
                    state(if tick == 5 { 0.00006 } else { 0. }, 0.),
                    state(0., 0.),
                ],
            );
        }
        assert_eq!(m.report().status, "motion_exceeded");
        assert!((m.report().bodies[0].translation_path_m - 0.00012).abs() < 1e-15);
    }
    #[test]
    fn rotation_sign_and_combined_budget() {
        let mut m = monitor();
        for tick in 1..=10 {
            let mut s = state(tick as f64 * 0.000006, tick as f64 * 0.0003);
            if tick % 2 == 1 {
                for q in &mut s.pose[3..] {
                    *q = -*q;
                }
            }
            m.observe(tick, vec![s, state(0., 0.)]);
        }
        let r = m.report();
        assert!((r.bodies[0].rotation_path_rad - 0.003).abs() < 1e-14);
        assert_eq!(r.status, "motion_exceeded"); // 60 um translation + 60 um rotation.
    }
    #[test]
    fn nonfinite_and_lifecycle_discontinuity_reject_stale_evidence() {
        let mut m = monitor();
        for tick in 1..=10 {
            m.observe(tick, vec![state(0., 0.); 2]);
        }
        assert!(m.report().settled);
        let mut bad = state(0., 0.);
        bad.velocity[3] = f64::NAN;
        m.observe(11, vec![bad, state(0., 0.)]);
        assert_eq!(m.report().status, "nonfinite_state");
        for tick in 12..=21 {
            m.observe(tick, vec![state(0., 0.); 2]);
        }
        assert_eq!(m.report().status, "nonfinite_state");
        m.observe(22, vec![state(0., 0.); 2]);
        assert!(m.report().settled);
        let epoch = m.epoch();
        m.observe(24, vec![state(0., 0.); 2]);
        assert_eq!(m.report().status, "insufficient_time");
        assert!(m.epoch() > epoch);
        m.restart(0, vec![spec(1)], vec![state(0., 0.)], "reset");
        assert_eq!(m.report().observed_ticks, 0);
        assert_eq!(m.report().invalidation, "reset");
    }
    #[test]
    fn rotation_alone_and_zero_threshold() {
        let mut m = monitor();
        for tick in 1..=10 {
            m.observe(tick, vec![state(0., tick as f64 * 0.0006), state(0., 0.)]);
        }
        assert_eq!(m.report().status, "motion_exceeded");
        assert_eq!(m.report().bodies[0].translation_path_m, 0.);
        let mut m = Monitor::default();
        m.configure(0.1, 0., 0.1, 0, vec![spec(1)], vec![state(0., 0.)])
            .unwrap();
        m.observe(1, vec![state(0., 0.)]);
        assert!(m.report().settled);
        m.observe(2, vec![state(1e-15, 0.)]);
        assert!(!m.report().settled);
    }
    #[test]
    fn invalid_quaternions_and_infinite_positions_reject() {
        for field in [0, 3, 6] {
            let mut m = monitor();
            let mut bad = state(0., 0.);
            bad.pose[field] = f64::INFINITY;
            m.observe(1, vec![bad, state(0., 0.)]);
            assert_eq!(m.report().status, "nonfinite_state");
        }
        let mut m = monitor();
        let mut bad = state(0., 0.);
        bad.pose[3..].fill(0.);
        m.observe(1, vec![bad, state(0., 0.)]);
        assert_eq!(m.report().status, "nonfinite_state");
    }
    #[test]
    fn envelope_distinguishes_bounded_jitter_from_path_and_creep() {
        let mut m = monitor();
        for tick in 1..=10 {
            m.observe(
                tick,
                vec![
                    state(if tick % 2 == 0 { 0. } else { 0.00002 }, 0.),
                    state(0., 0.),
                ],
            );
        }
        let r = m.report_for(Criterion::Envelope);
        assert_eq!(r.path_status, "motion_exceeded");
        assert_eq!(r.envelope_status, "settled");
        assert!(r.settled);
        assert!((r.bodies[0].envelope_bound_m - 0.00002).abs() < 1e-15);
        assert!(!m.report().settled); // Default is still cumulative path.
        for tick in 11..=20 {
            m.observe(
                tick,
                vec![state((tick - 10) as f64 * 0.000011, 0.), state(0., 0.)],
            );
        }
        assert_eq!(m.report_for(Criterion::Envelope).status, "motion_exceeded");
    }
    #[test]
    fn envelope_uses_both_ends_and_interior_then_evicts_old_poses() {
        let mut m = monitor();
        for tick in 1..=10 {
            m.observe(
                tick,
                vec![
                    state(if tick == 5 { 0.0002 } else { 0. }, 0.),
                    state(0., 0.),
                ],
            );
        }
        assert!(!m.report_for(Criterion::Envelope).settled); // Endpoints alone miss this.
        for tick in 11..=15 {
            m.observe(tick, vec![state(0., 0.); 2]);
        }
        assert!(!m.report_for(Criterion::Envelope).settled); // Tick 5 still starts first edge.
        m.observe(16, vec![state(0., 0.); 2]);
        assert!(m.report_for(Criterion::Envelope).settled);
        assert_eq!(m.history.len(), 10);
        assert_eq!(m.report().start_tick, 6);
    }
    #[test]
    fn envelope_bounds_brute_force_pose_pairs_with_sign_flips_and_near_pi() {
        let mut poses = Vec::new();
        // Different rotation axes and both sides of 180 degrees, plus q/-q.
        for i in 0..31 {
            let axis = rapier3d::na::Unit::new_normalize(rapier3d::na::Vector3::<f64>::new(
                1.,
                (i as f64 * 0.71).sin(),
                (i as f64 * 0.37).cos(),
            ));
            let angle = if i < 10 {
                1e-8 * i as f64
            } else {
                std::f64::consts::PI + (i as f64 - 20.) * 0.001
            };
            let q = rapier3d::na::UnitQuaternion::from_axis_angle(&axis, angle);
            let sign = if i % 2 == 0 { 1. } else { -1. };
            poses.push([
                i as f64 * 1e-6,
                (i as f64).sin() * 1e-5,
                0.,
                sign * q.w,
                sign * q.i,
                sign * q.j,
                sign * q.k,
            ]);
        }
        // Check every suffix: reanchoring after eviction must remain conservative.
        for start in 0..poses.len() {
            let mut envelope = Envelope::new(poses[start]);
            for &p in &poses[start..] {
                envelope.observe(p);
            }
            let (translation, rotation, bound) = envelope.bounds(0.02);
            for a in &poses[start..] {
                for b in &poses[start..] {
                    let t = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
                    // Independent relative-rotation calculation, not the
                    // range/chord expression under test.
                    let quaternion = |p: &[f64; 7]| {
                        rapier3d::na::UnitQuaternion::new_normalize(rapier3d::na::Quaternion::new(
                            p[3], p[4], p[5], p[6],
                        ))
                    };
                    let angle = quaternion(a).angle_to(&quaternion(b));
                    assert!(t <= translation + 1e-15);
                    assert!(angle <= rotation + 1e-14);
                    assert!(t + 0.02 * angle <= bound + 1e-14);
                }
            }
        }
        let mut envelope = Envelope::new(poses[15]);
        envelope.observe(poses[15]);
        let mut negative = poses[15];
        for q in &mut negative[3..] {
            *q = -*q;
        }
        envelope.observe(negative);
        assert!(envelope.bounds(0.02).2 < 1e-15);
    }
    #[test]
    fn envelope_never_bypasses_nonfinite_short_or_reset_evidence() {
        let mut m = monitor();
        assert_eq!(
            m.report_for(Criterion::Envelope).status,
            "insufficient_time"
        );
        let mut bad = state(0., 0.);
        bad.velocity[0] = f64::NAN;
        m.observe(1, vec![bad, state(0., 0.)]);
        assert_eq!(m.report_for(Criterion::Envelope).status, "nonfinite_state");
        m.restart(0, vec![spec(1)], vec![state(0., 0.)], "spawn");
        assert_eq!(
            m.report_for(Criterion::Envelope).status,
            "insufficient_time"
        );
    }
    #[test]
    fn invalid_config_is_fail_atomic_and_empty_never_settles() {
        let mut m = monitor();
        let epoch = m.epoch();
        for window in [0., -1., f64::NAN, f64::INFINITY, 1e12] {
            assert!(m.configure(window, 0.0001, 0.1, 0, vec![], vec![]).is_err());
        }
        assert_eq!(m.epoch(), epoch);
        let mut m = Monitor::default();
        m.configure(0.25, 0.0001, 0.1, 0, vec![], vec![]).unwrap();
        assert_eq!(m.config.as_ref().unwrap().required_ticks, 3);
        for tick in 1..=3 {
            m.observe(tick, vec![]);
        }
        assert_eq!(m.report().status, "empty_world");
    }
}
