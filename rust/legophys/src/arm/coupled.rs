use super::dynamics::{jacobians, Jacobian, Q};
use super::*;
#[cfg(test)]
mod unreachable_pick;
use rapier3d::parry::{bounding_volume::BoundingVolume, query::ContactManifoldsWorkspace};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

fn geometry(n: Node, assets: &Path) -> (Isometry3<f32>, SharedShape) {
    let mut pose = Pose::translation(0., 0., 0.);
    pose.translation.vector = V::from(values::<3>(n, "pos")) * 1000.;
    if n.has_attribute("quat") {
        pose = frame(n);
    }
    if n.has_attribute("euler") {
        let [x, y, z] = values(n, "euler");
        pose.rotation = UnitQuaternion::from_euler_angles(x, y, z);
    }
    let shape = match n.attribute("type").unwrap() {
        "box" => {
            let [x, y, z] = values::<3>(n, "size").map(|a| (a * 1000.) as f32);
            SharedShape::cuboid(x, y, z)
        }
        "sphere" => SharedShape::ball((values::<1>(n, "size")[0] * 1000.) as f32),
        "capsule" => {
            let [r, h] = values::<2>(n, "size").map(|a| (a * 1000.) as f32);
            SharedShape::capsule_z(h, r)
        }
        "mesh" => {
            let mesh = n.attribute("mesh").unwrap();
            assert!(mesh.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
            let data = std::fs::read(assets.join(format!("{mesh}.stl"))).unwrap();
            let count = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
            assert_eq!(data.len(), 84 + 50 * count);
            let points: Vec<_> = data[84..]
                .chunks_exact(50)
                .flat_map(|triangle| triangle[12..48].chunks_exact(12))
                .map(|v| {
                    rapier3d::na::Point3::from(std::array::from_fn::<_, 3, _>(|i| {
                        1000. * f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())
                    }))
                })
                .collect();
            crate::face_normal::convex_hull(&points).unwrap()
        }
        kind => panic!("unknown geometry {kind}"),
    };
    (pose.cast(), shape)
}

/// Only read: what versions 0.6 remembered of one pair of link and body.
#[derive(Default, Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Cache {
    start: Pose,
    gap: f64,
    manifolds: Vec<ContactManifold<(), V>>,
    workspace: Option<ContactManifoldsWorkspace>,
}

/// A contact of the arm in the last tick, for those who ask. Fields that nothing fills keep saved worlds readable.
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
struct Row {
    approach_speed: f64,
    angular: Jacobian,
    spin_response: Jacobian,
    torque: V,
    gap: f64,
    slot: (usize, usize, usize, usize),
    arm: V,
    normal: V,
    jac: Jacobian,
    response: Jacobian,
    k: M,
    impulse: V,
    /// Sliding friction coefficient of this row (tangent impulse cap = mu * normal load). Arm::contact_friction.
    mu: f64,
}
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
pub(crate) struct External {
    pub profile: [f64; 7],
    pub balance: [f64; 9],
    pub goal: Q,
    pub allowed: BTreeSet<(usize, usize, u32, u32)>,
    pub self_contacts: Vec<(usize, usize, f64)>,
    /// Servo firmware internal target (rate-limited toward `goal`); None until the first tick.
    #[cfg_attr(feature = "python", serde(default))]
    pub smooth_goal: Option<Q>,
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
pub(crate) struct Robot {
    pub external: Option<External>,
    model: Arm,
    shapes: [SharedShape; 6],
    cache: BTreeMap<(usize, usize), Cache>,
    rows: Vec<Row>,
    base: V,
    pub q: Q,
    dq: Q,
    pub depth: f64,
    pub worst: (usize, usize, u32, f64),
    pub original: bool,
    pub legacy: bool,
    pub contacts: Vec<(usize, usize, f64)>,
    pub target: usize,
    origin: Pose,
    wrist_goal: f64,
    paired: bool,
    hold: Option<Pose>,
    pub slip: f64,
    /// Inverse of the joints' mass matrix in this tick.
    #[cfg_attr(feature = "python", serde(skip))]
    inverse: super::dynamics::Mass,
}

pub(crate) const BRICK_KG: f64 = 0.00267006731413;
fn servo_implicit() -> bool {
    // 0.6.12: MuJoCo position-actuator semantics are the default. The old
    // explicit servo path: LEGOPHYS_SERVO_EXPLICIT=1 (or LEGOPHYS_SERVO_IMPLICIT=0).
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("LEGOPHYS_SERVO_IMPLICIT").ok().as_deref() != Some("0")
            && std::env::var("LEGOPHYS_SERVO_EXPLICIT").ok().as_deref() != Some("1")
    })
}
const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
const GRIP_HEIGHT: f64 = 96.;
impl Robot {
    pub fn frames(&self) -> [Pose; 6] {
        self.frames_at(self.q.into())
    }
    /// The speed of a link's points at `origin` (mm), and its spin, from the joints' speeds.
    pub(crate) fn link_speed(frames: &[Pose; 6], link: usize, origin: &V) -> [[f64; 6]; 6] {
        let (linear, angular) = jacobians(frames, link, origin * 0.001);
        std::array::from_fn(|i| std::array::from_fn(|j| if i < 3 { linear[(i, j)] * 1000. } else { angular[(i - 3, j)] }))
    }
    /// Contacts between the arm's own links that may touch: links i and j, unit normal from i to j, gap (mm), point (mm)
    /// and sub-shapes. `shapes` stand for the links' own.
    /// Links, normal, gap, point, and the parts that meet with a number that the point keeps from tick to tick.
    pub(crate) fn self_touches(&mut self, frames: &[Pose; 6], shapes: &[SharedShape]) -> Vec<(usize, usize, V, f64, V, [u32; 3])> {
        const MARGIN: f32 = 0.3;
        let mut out = Vec::new();
        let Some(driver) = &mut self.external else { return out };
        driver.self_contacts.clear();
        let boxes: Vec<_> = (0..6).map(|i| shapes[i].compute_aabb(&frames[i].cast()).loosened(MARGIN)).collect();
        for i in 0..6 {
            for j in 0..i {
                if !driver.allowed.iter().any(|a| (a.0, a.1) == (i, j)) || !boxes[i].intersects(&boxes[j]) {
                    continue;
                }
                let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                crate::guarded::manifolds(&DefaultQueryDispatcher, &frames[i].inv_mul(&frames[j]).cast(), shapes[i].as_ref(), shapes[j].as_ref(), MARGIN, &mut manifolds, &mut None);
                for m in manifolds.iter().filter(|m| driver.allowed.contains(&(i, j, m.subshape1, m.subshape2))) {
                    let local = m.subshape_pos1.unwrap_or_default();
                    let Some(normal) = (frames[i].rotation * (local.rotation * m.local_n1).cast::<f64>()).try_normalize(0.) else { continue };
                    for p in m.points.iter().filter(|p| p.dist <= MARGIN) {
                        if p.dist <= 0.005 {
                            driver.self_contacts.push((i, j, p.dist as f64));
                        }
                        let mut id = [m.subshape1, m.subshape2, p.fid1.0, p.fid2.0].iter().fold(0x811c_9dc5u32, |h, x| (h ^ x).wrapping_mul(0x0100_0193).rotate_left(13));
                        while out.iter().rev().take_while(|o: &&(usize, usize, V, f64, V, [u32; 3])| (o.0, o.1) == (i, j)).any(|o| o.5[2] == id) {
                            id = id.wrapping_add(1);
                        }
                        out.push((i, j, normal, p.dist as f64, (frames[i] * (local * p.local_p1).cast::<f64>()).coords, [m.subshape1, m.subshape2, id]));
                    }
                }
            }
        }
        out
    }
    /// Keep what the real-time step found at the arm for those who ask: link, body, normal and impulse (on the body),
    /// gap and point (mm).
    pub(crate) fn record(&mut self, frames: &[Pose; 6], dt: f64, found: impl Iterator<Item = (usize, usize, V, V, f64, V)>) {
        self.rows.clear();
        self.contacts.clear();
        for (link, body, normal, impulse, gap, point) in found {
            if gap <= 0.005 {
                self.contacts.push((link, body, gap));
            }
            if -gap > self.depth {
                self.depth = -gap;
            }
            if let (5, Some(driver)) = (link, &mut self.external) {
                let factor = BRICK_KG * 1e-6 / dt;
                let j: V = (jacobians(frames, link, point * 0.001).0.column(5) * 1000.).into();
                let along = normal * normal.dot(&impulse);
                driver.balance[4] -= factor * j.dot(&along);
                driver.balance[5] -= factor * j.dot(&(impulse - along));
                driver.balance[7] += factor * 1000. * normal.dot(&impulse);
                driver.balance[8] += factor * 1000. * normal.dot(&impulse) * j.dot(&normal).abs();
            }
            self.rows.push(Row {
                approach_speed: 0., angular: Jacobian::zeros(), spin_response: Jacobian::zeros(), torque: V::zeros(), gap, slot: (link, body, 0, 0),
                arm: V::zeros(), normal, jac: Jacobian::zeros(), response: Jacobian::zeros(), k: M::zeros(), impulse, mu: 0.,
            });
        }
    }
    pub(crate) fn link_shapes(&self) -> &[SharedShape] {
        &self.shapes
    }
    pub(crate) fn link_friction(&self, link: usize) -> f64 {
        self.model.contact_friction(link)
    }
    /// Link frames (mm) at an arbitrary joint vector; pure, no state change.
    pub fn frames_at(&self, q: [f64; 6]) -> [Pose; 6] {
        self.model.frames(q).map(|mut p| {
            p.translation.vector += self.base;
            p
        })
    }
    pub fn limits(&self) -> [[f64; 2]; 6] {
        self.model.limits()
    }
    /// Joint torques (N m) the servos must supply to hold pose `q` at rest: the arm model's dynamics bias at dq = 0
    /// (gravity; the same term non-external mode feeds forward as bias/kp). Pure.
    pub fn gravity_torque(&self, q: [f64; 6]) -> [f64; 6] {
        let frames = self.model.frames(q);
        let (_, bias) = self.model.dynamics(&frames, Q::zeros());
        std::array::from_fn(|i| bias[i])
    }
    /// Position gain of the servo model (N m/rad).
    pub fn servo_kp(&self) -> f64 {
        self.model.kp
    }
    /// Dry friction of every joint, N m.
    pub(crate) fn joint_friction(&self) -> f64 {
        self.model.frictionloss
    }
    /// Static-friction band of the servo model: frictionloss / kp (rad).
    pub fn servo_friction_band(&self) -> f64 {
        self.model.frictionloss / self.model.kp
    }
    #[cfg(feature = "python")]
    pub fn settlement_radii(&self) -> [f64; 6] {
        std::array::from_fn(|i| crate::settlement::collision_radius(&self.shapes[i]))
    }
    #[cfg(feature = "python")]
    pub fn joint_velocities(&self) -> [f64; 6] {
        self.dq.into()
    }
    #[cfg(feature = "python")]
    pub fn link_velocities(&self) -> [[f64; 6]; 6] {
        let frames = self.frames();
        std::array::from_fn(|i| {
            let (jv, jw) = jacobians(&frames, i, frames[i].translation.vector * 0.001);
            let v = jv * self.dq;
            let w = jw * self.dq;
            [v.x, v.y, v.z, w.x, w.y, w.z]
        })
    }
    #[cfg(feature = "python")]
    pub fn current_self_contacts(&self) -> Vec<(usize, usize, f64)> {
        let Some(driver) = &self.external else {
            return vec![];
        };
        let frames = self.frames();
        let mut hits = vec![];
        for i in 0..6 {
            for j in 0..i {
                if !self.shapes[i]
                    .compute_aabb(&frames[i].cast())
                    .intersects(&self.shapes[j].compute_aabb(&frames[j].cast()))
                {
                    continue;
                }
                let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                crate::guarded::manifolds(
                    &DefaultQueryDispatcher,
                    &frames[i].inv_mul(&frames[j]).cast(),
                    self.shapes[i].as_ref(),
                    self.shapes[j].as_ref(),
                    0.,
                    &mut manifolds,
                    &mut None,
                );
                let gap = manifolds
                    .iter()
                    .filter(|m| driver.allowed.contains(&(i, j, m.subshape1, m.subshape2)))
                    .flat_map(|m| &m.points)
                    .map(|p| p.dist)
                    .filter(|d| *d < 0.)
                    .min_by(f32::total_cmp);
                if let Some(gap) = gap {
                    hits.push((i, j, f64::from(gap) * 0.001));
                }
            }
        }
        hits
    }
    pub fn load(
        path: &Path,
        poses: &[Pose],
        brick: &SharedShape,
        original: bool,
        accessible: bool,
        paired: bool,
    ) -> Result<Self, String> {
        let xml = std::fs::read_to_string(path).unwrap();
        let model = Arm::load(&xml);
        model.check_dynamics();
        let doc = roxmltree::Document::parse(&xml).unwrap();
        let assets = path.parent().unwrap().join("assets");
        let shapes: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("joint") && n.attribute("type") == Some("hinge"))
            .map(|joint| {
                let body = joint.parent().unwrap();
                let parts = body
                    .descendants()
                    .filter(|n| {
                        n.has_tag_name("geom")
                            && matches!(
                                n.attribute("class"),
                                Some("collision" | "collision_gripper" | "collision_gripper_mesh")
                            )
                            && n.ancestors().find(|p| {
                                p.has_tag_name("body")
                                    && p.children().any(|j| j.has_tag_name("joint"))
                            }) == Some(body)
                    })
                    .map(|n| geometry(n, &assets))
                    .collect();
                SharedShape::compound(parts)
            })
            .collect();
        let target = 85;
        let origin = poses[target];
        let yaw = origin.rotation.euler_angles().2 + if original { HALF_PI } else { -HALF_PI };
        let mut q = Q::new(
            0.,
            0.4,
            0.,
            HALF_PI - 0.4,
            yaw + 0.048679515,
            if original { 0.09 } else { 0.04 },
        );
        let base = V::new(
            origin.translation.x - 244.,
            origin.translation.y + 0.1778,
            0.,
        ) - (if original { 0. } else { 0.85 }) * V::new(yaw.cos(), yaw.sin(), 0.);
        let seed = q;
        if let Err(e) = Self::ik(&model, &mut q, origin.translation.z + GRIP_HEIGHT + 65.) {
            // The default target only seeds the accessible search, which
            // picks its own reachable target; otherwise it is the target.
            if original || !accessible {
                return Err(e);
            }
            q = seed;
        }
        let mut robot = Self {
            external: None,
            model,
            shapes: shapes.try_into().ok().unwrap(),
            cache: BTreeMap::new(),
            rows: vec![],
            base,
            q,
            dq: Q::zeros(),
            depth: 0.,
            worst: (0, 0, 0, 0.),
            original,
            legacy: original && std::env::args().any(|v| v == "--unprojected"),
            contacts: vec![],
            target,
            origin,
            wrist_goal: q[4],
            paired,
            hold: None,
            slip: 0.,
            inverse: super::dynamics::Mass::zeros(),
        };
        if !original && accessible {
            let mut best = None;
            for (i, p) in poses.iter().enumerate().skip(1) {
                if (p.rotation * V::z()).z < 0.999 {
                    continue;
                }
                for side in [-1., 1.] {
                    let angle = p.rotation.euler_angles().2 + side * HALF_PI;
                    let angle = angle.sin().atan2(angle.cos());
                    if angle.abs() > 2.6 {
                        continue;
                    }
                    robot.origin = *p;
                    robot.q = q;
                    robot.q[4] = angle + 0.048679515;
                    robot.base = V::new(p.translation.x - 244., p.translation.y + 0.1778, 0.)
                        - 0.85 * V::new(angle.cos(), angle.sin(), 0.);
                    // A target with no IK solution (approach or grip
                    // height) is excluded, never planned.
                    if Self::ik(
                        &robot.model,
                        &mut robot.q,
                        p.translation.z + GRIP_HEIGHT + 65.,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    let Ok(score) = robot.clear_approach(poses, brick) else {
                        continue;
                    };
                    if best.is_none_or(|(cost, _, _, _)| score < cost) {
                        best = Some((score, i, robot.q, robot.base));
                    }
                }
            }
            let Some((cost, i, q, base)) = best else {
                return Err("no reachable upright target".into());
            };
            println!("selected {i} cost {cost}");
            robot.target = i;
            robot.origin = poses[i];
            robot.q = q;
            robot.wrist_goal = q[4];
            robot.base = base;
        } else if !original {
            robot.clear_approach(poses, brick)?;
        }
        println!(
            "target {} up {:?}",
            robot.target,
            robot.origin.rotation * V::z()
        );
        Ok(robot)
    }
    #[cfg(any(test, feature = "python"))]
    pub fn driven(
        mut model: Arm,
        base: Pose,
        shapes: [SharedShape; 6],
        initial: [f64; 6],
        allowed: BTreeSet<(usize, usize, u32, u32)>,
    ) -> Self {
        model.links[0] = base * model.links[0];
        let q = Q::from(initial);
        Self {
            model,
            shapes,
            q,
            dq: Q::zeros(),
            base: V::zeros(),
            external: Some(External {
                profile: [0.; 7],
                balance: [0.; 9],
                goal: q,
                allowed,
                self_contacts: vec![],
                smooth_goal: None,
            }),
            cache: BTreeMap::new(),
            rows: vec![],
            depth: 0.,
            worst: (0, 0, 0, 0.),
            original: false,
            legacy: false,
            contacts: vec![],
            target: 0,
            origin: Pose::identity(),
            wrist_goal: q[4],
            paired: false,
            hold: None,
            slip: 0.,
            inverse: super::dynamics::Mass::zeros(),
        }
    }
    /// `solver_step`: the time (s) the rows' impulses act over.
    #[cfg(feature = "python")]
    pub fn jaw_loads(&self, body: usize, solver_step: f64) -> [f64; 2] {
        let mut forces = [0.; 2];
        for row in &self.rows {
            let (link, b, _, _) = row.slot;
            if b == body && (4..6).contains(&link) && row.gap <= 0.1 {
                let force = row.normal.dot(&row.impulse) * BRICK_KG * 0.001 / solver_step;
                if force > 1e-5 {
                    forces[link - 4] += force;
                }
            }
        }
        forces
    }
    fn clear_approach(&mut self, poses: &[Pose], brick: &SharedShape) -> Result<f64, String> {
        let mut q = self.q;
        Self::ik(&self.model, &mut q, self.origin.translation.z + GRIP_HEIGHT)?;
        let frames = self.model.frames(q.into());
        let bounds: Vec<_> = poses
            .iter()
            .map(|p| brick.compute_aabb(&p.cast()))
            .collect();
        let mut best = (f64::INFINITY, self.base);
        for index in -18i32..=18 {
            let shift = index as f64 * 0.5;
            let base = self.base + frames[4].rotation * V::y() * shift;
            let mut cost = shift.abs() * 0.001;
            for i in [4, 5] {
                for h in (0..=48).step_by(2) {
                    let mut f = frames[i];
                    f.translation.vector += base + V::z() * h as f64;
                    let aabb = self.shapes[i].compute_aabb(&f.cast());
                    for (j, p) in poses.iter().enumerate().skip(1) {
                        if !aabb.intersects(&bounds[j]) {
                            continue;
                        }
                        if let Some(c) = rapier3d::parry::query::contact(
                            &f.cast(),
                            self.shapes[i].as_ref(),
                            &p.cast(),
                            brick.as_ref(),
                            0.05,
                        )
                        .unwrap()
                        {
                            cost += (0.05 - c.dist as f64).max(0.);
                        }
                    }
                }
            }
            if cost < best.0 {
                best = (cost, base);
            }
        }
        println!("approach shift {:?} cost {}", best.1 - self.base, best.0);
        self.base = best.1;
        Ok(best.0)
    }
    /// Planar IK for the gripper at height `z`. Returns Err (q left at the
    /// last iterate) when no solution converges, e.g. a target above reach.
    fn ik(model: &Arm, q: &mut Q, z: f64) -> Result<(), String> {
        for _ in 0..12 {
            q[3] = HALF_PI - q[1] - q[2];
            let frames = model.frames((*q).into());
            let p = frames[4].translation.vector;
            let error = rapier3d::na::Vector2::new(244. - p.x, z - p.z);
            if error.norm() < 1e-7 {
                return Ok(());
            }
            let (j, _) = jacobians(&frames, 4, p * 0.001);
            let jac =
                rapier3d::na::Matrix2::from_fn(|r, c| 1000. * (j[(2 * r, 1 + c)] - j[(2 * r, 3)]));
            let Some(inverse) = jac.try_inverse() else {
                return Err(format!("unreachable z {z} q {q:?} (singular)"));
            };
            let delta = inverse * error;
            q[1] += delta[0];
            q[2] += delta[1];
        }
        Err(format!("unreachable z {z} q {q:?}"))
    }
    /// Bring the joints' speeds to what motors, gravity and inertia make of them in this tick; the step solves them with
    /// the contacts.
    pub fn prepare(&mut self, t: f64, dt: f64, poses: &[Pose]) {
        let smooth = |x: f64| {
            let u = x.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        let height = 65. * (1. - smooth(t / 1.2) + smooth((t - 1.9) / 1.4));
        let mut goal = self.q;
        if let Some(driver) = &mut self.external {
            goal = driver.goal;
            // STS3215 firmware: its P loop tracks an internal target that moves toward the commanded goal at most
            // max_velocity (BAM feetech/actuator.py q_target_smooth; fitted 4.92 rad/s at 12 V). Seeded at q.
            let vmax = self.model.servo_max_target_velocity;
            if vmax > 0. && !crate::env_flag!("LEGOPHYS_NO_SERVO_SLEW") {
                let mut s = driver.smooth_goal.unwrap_or(self.q);
                for i in 0..6 {
                    s[i] += (goal[i] - s[i]).clamp(-vmax * dt, vmax * dt);
                }
                driver.smooth_goal = Some(s);
                goal = s;
            }
        } else {
            // Runtime goal: on no solution keep the previous goal (the
            // selected target was checked reachable at both end heights).
            let previous = goal;
            if Self::ik(
                &self.model,
                &mut goal,
                self.origin.translation.z + GRIP_HEIGHT + height,
            )
            .is_err()
            {
                goal = previous;
            }
            goal[0] = 0.;
            goal[4] = self.wrist_goal;
            goal[5] = 0.04 - 0.035 * smooth((t - 1.25) / 0.55);
            if self.original {
                goal[5] = 0.09 - 0.094 * smooth((t - 1.25) / 0.55);
            }
        }
        let mut frames = self.model.frames(self.q.into());
        let frames_mass = self.model.dynamics(&frames, self.dq);
        let (mut mass, bias) = frames_mass;
        let implicit = servo_implicit();
        // LEGOPHYS_SERVO_IMPLICIT=1 (experiment, changes arm numerics): MuJoCo
        // position-actuator semantics. The forcerange clamp applies to the
        // actuator force kp*e - kv_act*dq only; passive joint damping is NOT
        // clamped; damping (always) and kv_act (while unsaturated) are
        // integrated implicitly (implicitfast): M' = M + dt*diag(D_eff).
        let kv_act = if implicit { self.model.kv - self.model.damping } else { self.model.kv };
        let mut saturated = [false; 6];
        let motor = Q::from_fn(|i, _| {
            let [lo, hi] = self.model.limits[i];
            let control = (goal[i]
                + if self.external.is_some() {
                    0.
                } else {
                    bias[i] / self.model.kp
                })
            .clamp(lo, hi);
            // Firmware dead zone: no position torque while |error| <= deadband (Cornier: ~1.5 ticks = 2.3 mrad).
            let mut err = control - self.q[i];
            if err.abs() <= self.model.servo_deadband && !crate::env_flag!("LEGOPHYS_NO_SERVO_DEADBAND") {
                err = 0.;
            }
            let raw = self.model.kp * err - kv_act * self.dq[i];
            let clamped = raw.clamp(-self.model.torque_limit(i), self.model.torque_limit(i));
            saturated[i] = clamped != raw;
            if implicit {
                clamped - self.model.damping * self.dq[i]
            } else {
                clamped
            }
        });
        if implicit {
            for i in 0..6 {
                mass[(i, i)] += dt * (self.model.damping + if saturated[i] { 0. } else { kv_act });
            }
        }
        let inv = mass.try_inverse().unwrap();
        self.inverse = inv;
        if let Some(driver) = &mut self.external {
            driver.balance = [self.q[5], self.dq[5], motor[5], bias[5], 0., 0., 0., 0., 0.];
        }
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::actuation(t, dt, self.q.into(), self.dq.into(), motor.into(), bias.into(),
                std::array::from_fn(|r| std::array::from_fn(|c| mass[(r,c)])));
        }
        // Joint dry friction is passive, outside motor saturation. The step
        // takes it into the solve with the contacts, unless told otherwise.
        let passive = if crate::joints_in_solve() { 0. } else { self.model.frictionloss };
        super::dry_friction::kick(&mut self.dq, inv, motor, bias, dt, [passive;6])
            .expect("invalid coupled joint dry-friction step");
        for f in &mut frames {
            f.translation.vector += self.base;
        }
        let relative = frames[4].inv_mul(&poses[self.target]);
        if self.external.is_none() && t >= 1.9 {
            let held = self.hold.get_or_insert(relative);
            self.slip = self
                .slip
                .max(held.inv_mul(&relative).translation.vector.norm());
        }
        self.contacts.clear();
        self.rows.clear();
        self.cache.clear();
    }
    /// The joints' speeds, and their inverse mass (per impulse in the solver's unit).
    pub fn direct(&self) -> (Q, super::dynamics::Mass) {
        (self.dq, self.inverse * (BRICK_KG * 1e-6))
    }
    /// Take the joints' speeds that the step has solved, and move by them.
    pub fn integrate(&mut self, dt: f64, dq: Q) {
        self.dq = dq;
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::arm_finish_pass();
        }
        for i in 0..6 {
            let [lo, hi] = self.model.limits[i];
            let before_q = self.q[i];
            let before_dq = self.dq[i];
            let next = super::dynamics::coordinate_drift(self.q[i], self.dq[i], dt, 0.);
            self.q[i] = next.clamp(lo, hi);
            if next != self.q[i] {
                self.dq[i] = 0.;
            }
            if crate::impulse_ledger::active() {
                let delta_q = self.q[i]-(before_q+dt*before_dq);
                let delta_dq = self.dq[i]-before_dq;
                if delta_q != 0. || delta_dq != 0. {
                    let mut q = [0.;6];
                    let mut dq = [0.;6];
                    q[i] = delta_q;
                    dq[i] = delta_dq;
                    crate::impulse_ledger::joint_change("arm_joint_limit", Some(i), q, dq);
                }
            }
        }
    }
}

