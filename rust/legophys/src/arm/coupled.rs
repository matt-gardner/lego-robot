use super::dynamics::{jacobians, Jacobian, Q};
use super::*;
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
            SharedShape::convex_hull(&points).unwrap()
        }
        kind => panic!("unknown geometry {kind}"),
    };
    (pose.cast(), shape)
}

#[derive(Default)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Cache {
    start: Pose,
    gap: f64,
    manifolds: Vec<ContactManifold<(), V>>,
    workspace: Option<ContactManifoldsWorkspace>,
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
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
}
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct External {
    pub profile: [f64; 7],
    pub balance: [f64; 9],
    pub goal: Q,
    pub allowed: BTreeSet<(usize, usize, u32, u32)>,
    pub self_contacts: Vec<(usize, usize, f64)>,
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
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
}

/// Last solve's cached witnesses, expressed in pre-integration local frames.
#[cfg(feature = "python")]
pub(crate) struct ContactDiagnostic {
    pub link: usize,
    pub body: usize,
    pub subshapes: [u32; 2],
    pub row_slot: [usize; 4],
    pub feature_ids: [String; 2],
    pub point_link_m: [f64; 3],
    pub point_body_m: [f64; 3],
    pub normal_link: [f64; 3],
    pub normal_body: [f64; 3],
    pub normal_world: [f64; 3],
    pub gap_m: f64,
    pub approach_m_s: f64,
    pub impulse_ns: [f64; 3],
    pub angular_impulse_nms: [f64; 3],
}

#[cfg(feature = "python")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FrozenLocalSolve {
    bodies: Vec<Body>,
    contacts: Vec<Contact>,
    rows: Vec<Row>,
    dq: Q,
    paired: bool,
    legacy: bool,
}

/// Numeric constraint exchange, not a World/Robot snapshot. Hex binary64
/// values avoid JSON parser roundoff without changing normal scene parsing.
#[cfg(feature = "python")]
fn constraint_numbers(value: serde_json::Value, encode: bool) -> Result<serde_json::Value, String> {
    use serde_json::Value;
    Ok(match value {
        Value::Number(n) if encode && n.is_f64() => {
            Value::String(format!("f64:{:016x}", n.as_f64().unwrap().to_bits()))
        }
        Value::String(s) if !encode && s.starts_with("f64:") => {
            if s.len() != 20 { return Err("invalid constraint binary64 encoding".into()); }
            let bits = u64::from_str_radix(&s[4..], 16).map_err(|e| e.to_string())?;
            Value::Number(serde_json::Number::from_f64(f64::from_bits(bits))
                .ok_or("nonfinite constraint number")?)
        }
        Value::Array(values) => Value::Array(values.into_iter().map(|v| constraint_numbers(v, encode)).collect::<Result<_, _>>()?),
        Value::Object(values) => Value::Object(values.into_iter().map(|(k, v)| Ok((k, constraint_numbers(v, encode)?))).collect::<Result<_, String>>()?),
        other => other,
    })
}

pub(crate) const BRICK_KG: f64 = 0.00267006731413;
const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
const GRIP_HEIGHT: f64 = 96.;
impl Robot {
    pub fn frames(&self) -> [Pose; 6] {
        self.model.frames(self.q.into()).map(|mut p| {
            p.translation.vector += self.base;
            p
        })
    }
    #[cfg(feature = "python")]
    pub fn settlement_radii(&self) -> [f64; 6] {
        std::array::from_fn(|i| crate::settlement::collision_radius(&self.shapes[i]))
    }
    #[cfg(feature = "python")]
    pub(crate) fn contact_diagnostics(&self) -> Vec<ContactDiagnostic> {
        self.rows.iter().filter_map(|row| {
            let (link, body, mi, pi) = row.slot;
            if link >= 6 { return None; } // Self-contact rows are a separate constraint type.
            let manifold = &self.cache.get(&(link, body))?.manifolds[mi];
            let point = &manifold.points[pi];
            let first = manifold.subshape_pos1.unwrap_or_default();
            let second = manifold.subshape_pos2.unwrap_or_default();
            Some(ContactDiagnostic {
                link, body, subshapes: [manifold.subshape1, manifold.subshape2],
                row_slot: [link, body, mi, pi],
                feature_ids: [format!("{:?}", point.fid1), format!("{:?}", point.fid2)],
                point_link_m: (first * point.local_p1).coords.map(|v| f64::from(v) * 0.001).into(),
                point_body_m: (second * point.local_p2).coords.map(|v| f64::from(v) * 0.001).into(),
                normal_link: (first.rotation * manifold.local_n1).cast::<f64>().into(),
                normal_body: (second.rotation * manifold.local_n2).cast::<f64>().into(),
                normal_world: row.normal.into(), gap_m: row.gap * 0.001,
                approach_m_s: row.approach_speed * 0.001,
                impulse_ns: (row.impulse * (BRICK_KG * 0.001)).into(),
                angular_impulse_nms: (row.torque * (BRICK_KG * 1e-6)).into(),
            })
        }).collect()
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
    pub fn current_contacts(
        &self,
        poses: &[Pose],
        table: &SharedShape,
        homogeneous: &SharedShape,
        parts: &[pile::Part],
    ) -> Vec<(usize, usize, f64)> {
        let mut hits = vec![];
        for (i, f) in self.frames().iter().enumerate() {
            let bounds = self.shapes[i].compute_aabb(&f.cast());
            for (b, p) in poses.iter().enumerate() {
                let shape = if b == 0 {
                    table
                } else if parts.is_empty() {
                    homogeneous
                } else {
                    &parts[b - 1].shape
                };
                if !bounds.intersects(&shape.compute_aabb(&p.cast())) {
                    continue;
                }
                if let Some((depth, _, _)) = deepest_contact(&self.shapes[i], shape, &f.inv_mul(p))
                {
                    hits.push((i, b, -depth * 0.001));
                }
            }
        }
        hits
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
                DefaultQueryDispatcher
                    .contact_manifolds(
                        &frames[i].inv_mul(&frames[j]).cast(),
                        self.shapes[i].as_ref(),
                        self.shapes[j].as_ref(),
                        0.,
                        &mut manifolds,
                        &mut None,
                    )
                    .unwrap();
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
    ) -> Self {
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
        Self::ik(&model, &mut q, origin.translation.z + GRIP_HEIGHT + 65.);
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
                    Self::ik(
                        &robot.model,
                        &mut robot.q,
                        p.translation.z + GRIP_HEIGHT + 65.,
                    );
                    let score = robot.clear_approach(poses, brick);
                    if best.is_none_or(|(cost, _, _, _)| score < cost) {
                        best = Some((score, i, robot.q, robot.base));
                    }
                }
            }
            let (cost, i, q, base) = best.expect("no upright target");
            println!("selected {i} cost {cost}");
            robot.target = i;
            robot.origin = poses[i];
            robot.q = q;
            robot.wrist_goal = q[4];
            robot.base = base;
        } else if !original {
            robot.clear_approach(poses, brick);
        }
        println!(
            "target {} up {:?}",
            robot.target,
            robot.origin.rotation * V::z()
        );
        robot
    }
    #[cfg(feature = "python")]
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
        }
    }
    #[cfg(feature = "python")]
    pub fn jaw_loads(&self, body: usize, dt: f64) -> [f64; 2] {
        let mut forces = [0.; 2];
        for row in &self.rows {
            let (link, b, _, _) = row.slot;
            if b == body && (4..6).contains(&link) && row.gap <= 0.1 {
                let force = row.normal.dot(&row.impulse) * BRICK_KG * 0.001 / dt;
                if force > 1e-5 {
                    forces[link - 4] += force;
                }
            }
        }
        forces
    }
    fn clear_approach(&mut self, poses: &[Pose], brick: &SharedShape) -> f64 {
        let mut q = self.q;
        Self::ik(&self.model, &mut q, self.origin.translation.z + GRIP_HEIGHT);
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
        best.0
    }
    fn ik(model: &Arm, q: &mut Q, z: f64) {
        for _ in 0..12 {
            q[3] = HALF_PI - q[1] - q[2];
            let frames = model.frames((*q).into());
            let p = frames[4].translation.vector;
            let error = rapier3d::na::Vector2::new(244. - p.x, z - p.z);
            if error.norm() < 1e-7 {
                return;
            }
            let (j, _) = jacobians(&frames, 4, p * 0.001);
            let jac =
                rapier3d::na::Matrix2::from_fn(|r, c| 1000. * (j[(2 * r, 1 + c)] - j[(2 * r, 3)]));
            let delta = jac.try_inverse().unwrap() * error;
            q[1] += delta[0];
            q[2] += delta[1];
        }
        panic!("unreachable z {z} q {q:?}");
    }
    fn goal_at(&self, t: f64) -> Q {
        let smooth = |x: f64| {
            let u = x.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        let height = 65. * (1. - smooth(t / 1.2) + smooth((t - 1.9) / 1.4));
        let mut goal = self.q;
        if let Some(driver) = &self.external {
            goal = driver.goal;
        } else {
            Self::ik(
                &self.model,
                &mut goal,
                self.origin.translation.z + GRIP_HEIGHT + height,
            );
            goal[0] = 0.;
            goal[4] = self.wrist_goal;
            goal[5] = 0.04 - 0.035 * smooth((t - 1.25) / 0.55);
            if self.original {
                goal[5] = 0.09 - 0.094 * smooth((t - 1.25) / 0.55);
            }
        }
        goal
    }
    #[cfg(feature = "python")]
    pub(crate) fn command_diagnostic(&self, t: f64) -> [[f64; 6]; 4] {
        let goal = self.goal_at(t);
        let frames = self.model.frames(self.q.into());
        let (_, bias) = self.model.dynamics(&frames, self.dq);
        let control = Q::from_fn(|i, _| {
            let [lo, hi] = self.model.limits[i];
            (goal[i] + if self.external.is_some() { 0. } else { bias[i] / self.model.kp })
                .clamp(lo, hi)
        });
        let motor = Q::from_fn(|i, _| {
            (self.model.kp * (control[i] - self.q[i]) - self.model.kv * self.dq[i])
                .clamp(-self.model.torque, self.model.torque)
        });
        [goal.into(), control.into(), bias.into(), motor.into()]
    }
    pub fn prepare(
        &mut self,
        t: f64,
        dt: f64,
        poses: &[Pose],
        bodies: &mut [Body],
        geometry: &pile::Geometry,
    ) {
        let goal = self.goal_at(t);
        let mut frames = self.model.frames(self.q.into());
        let (mass, bias) = self.model.dynamics(&frames, self.dq);
        let inv = mass.try_inverse().unwrap();
        let motor = Q::from_fn(|i, _| {
            let [lo, hi] = self.model.limits[i];
            let control = (goal[i]
                + if self.external.is_some() {
                    0.
                } else {
                    bias[i] / self.model.kp
                })
            .clamp(lo, hi);
            (self.model.kp * (control - self.q[i]) - self.model.kv * self.dq[i])
                .clamp(-self.model.torque, self.model.torque)
        });
        if let Some(driver) = &mut self.external {
            driver.balance = [self.q[5], self.dq[5], motor[5], bias[5], 0., 0., 0., 0., 0.];
        }
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::actuation(t, dt, self.q.into(), self.dq.into(), motor.into(), bias.into(),
                std::array::from_fn(|r| std::array::from_fn(|c| mass[(r,c)])));
        }
        #[cfg(feature = "python")]
        let dq_before_motor = self.dq;
        self.dq += inv * (motor - bias) * dt;
        #[cfg(feature = "python")]
        if crate::pile::audit_step_number() == Some(1266) {
            let value = serde_json::json!({"bodies": bodies, "dq_after_motor": self.dq,
                "dq_before_motor": dq_before_motor, "q": self.q, "time_s": t, "dt_s": dt,
                "goal": goal, "bias_nm": bias, "motor_nm": motor,
                "arm_mass": mass, "arm_inverse_mass": inv, "poses": poses,
                "kp": self.model.kp, "kv": self.model.kv, "torque_limit_nm": self.model.torque,
                "joint_limits": self.model.limits});
            println!("frozen-prewarm-input 1266 {}", constraint_numbers(value, true).unwrap());
        }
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
        let margin = if self.legacy { 0.01 } else { 0.6 };
        let bounds: Vec<_> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| geometry.shape(i).compute_aabb(&p.cast()).loosened(margin))
            .collect();
        let links: Vec<_> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| self.shapes[i].compute_aabb(&f.cast()))
            .collect();
        self.cache
            .retain(|&(i, b), _| links[i].intersects(&bounds[b]));
        for (i, f) in frames.iter().enumerate() {
            for (b, p) in poses.iter().enumerate() {
                if !links[i].intersects(&bounds[b]) {
                    continue;
                }
                let pair = self.cache.entry((i, b)).or_default();
                pair.start = f.inv_mul(p);
                pair.gap = f64::from(margin);
                DefaultQueryDispatcher
                    .contact_manifolds(
                        &f.inv_mul(p).cast(),
                        self.shapes[i].as_ref(),
                        geometry.shape(b).as_ref(),
                        margin,
                        &mut pair.manifolds,
                        &mut pair.workspace,
                    )
                    .unwrap();
                if !self.legacy {
                    refresh_deep_pair(
                        &self.shapes[i],
                        geometry.shape(b),
                        &pair.start.cast(),
                        &mut pair.manifolds,
                        &mut pair.workspace,
                    );
                }
                crate::tube::refine(
                    &self.shapes[i],
                    geometry.shape(b),
                    &pair.start.cast(),
                    margin,
                    &mut pair.manifolds,
                );
                for (mi, m) in pair.manifolds.iter_mut().enumerate() {
                    let local = m.subshape_pos1.unwrap_or_default();
                    let normal =
                        (f.rotation * (local.rotation * m.local_n1).cast::<f64>()).normalize();
                    for (pi, pt) in m.points.iter_mut().enumerate() {
                        pair.gap = pair.gap.min(f64::from(pt.dist));
                        let speculative = pt.dist > 0.005;
                        if speculative {
                            pt.data = V::zeros();
                            if self.legacy {
                                continue;
                            }
                        } else {
                            self.contacts.push((i, b, pt.dist as f64));
                        }
                        if -f64::from(pt.dist) > self.depth {
                            self.depth = -f64::from(pt.dist);
                            self.worst = (i, b, m.subshape1, t);
                        }
                        let point = f * (local * pt.local_p1).cast::<f64>();
                        let arm = point - p * geometry.center(b);
                        let (linear, angular) = jacobians(&frames, i, point.coords * 0.001);
                        let jac = linear * 1000.;
                        let approach_speed = if speculative {
                            f64::from(pt.dist) / dt
                        } else {
                            0.
                        };
                        if speculative
                            && normal.dot(&(jac * self.dq - bodies[b].speed(arm))) + 5.
                                < approach_speed
                        {
                            continue;
                        }
                        let response = jac * inv * (BRICK_KG * 1e-6);
                        let k = bodies[b].response(arm) + jac * response.transpose();
                        self.rows.push(Row {
                            approach_speed,
                            angular,
                            spin_response: angular * inv * (BRICK_KG * 1e-6),
                            torque: V::zeros(),
                            gap: f64::from(pt.dist),
                            slot: (i, b, mi, pi),
                            normal,
                            arm,
                            jac,
                            response,
                            k,
                            impulse: pt.data,
                        });
                        if crate::impulse_ledger::active() {
                            crate::impulse_ledger::arm_template(self.rows.len()-1, crate::impulse_ledger::ArmTemplate {
                                producer: "arm_body_native_solver",
                                a: crate::impulse_ledger::Endpoint::arm(i, Some(m.subshape1), self.shapes[i].as_compound().is_some()),
                                b: crate::impulse_ledger::Endpoint::body(b, Some(m.subshape2), geometry.shape(b).as_compound().is_some()),
                                point_mm: point.coords, arms_mm: [point.coords-f.translation.vector, arm],
                                normal, gap_mm: f64::from(pt.dist), speculative,
                            });
                        }
                        self.dq -= response.transpose() * pt.data;
                        bodies[b].apply(arm, pt.data);
                    }
                }
            }
        }
        if let Some(driver) = &mut self.external {
            driver.self_contacts.clear();
            for i in 0..6 {
                for j in 0..i {
                    if !links[i].intersects(&links[j]) {
                        continue;
                    }
                    let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                    DefaultQueryDispatcher
                        .contact_manifolds(
                            &frames[i].inv_mul(&frames[j]).cast(),
                            self.shapes[i].as_ref(),
                            self.shapes[j].as_ref(),
                            0.01,
                            &mut manifolds,
                            &mut None,
                        )
                        .unwrap();
                    for m in manifolds {
                        if !driver.allowed.contains(&(i, j, m.subshape1, m.subshape2)) {
                            continue;
                        }
                        let local = m.subshape_pos1.unwrap_or_default();
                        let normal = (frames[i].rotation
                            * (local.rotation * m.local_n1).cast::<f64>())
                        .normalize();
                        for p in m.points {
                            if p.dist > 0.005 {
                                continue;
                            }
                            let point =
                                (frames[i] * (local * p.local_p1).cast::<f64>()).coords * 0.001;
                            let (vi, wi) = jacobians(&frames, i, point);
                            let (vj, wj) = jacobians(&frames, j, point);
                            let jac = (vi - vj) * 1000.;
                            let response = jac * inv * (BRICK_KG * 1e-6);
                            let k = jac * response.transpose();
                            driver.self_contacts.push((i, j, p.dist as f64));
                            if normal.dot(&(k * normal)) <= 1e-14 {
                                continue;
                            }
                            // The relative link Jacobian already accounts for both
                            // sides; the static endpoint contributes zero velocity.
                            self.rows.push(Row {
                                slot: (6 + i, 0, 0, 0),
                                arm: V::zeros(),
                                normal,
                                jac,
                                response,
                                k,
                                angular: wi - wj,
                                spin_response: Jacobian::zeros(),
                                torque: V::zeros(),
                                approach_speed: 0.,
                                gap: f64::from(p.dist),
                                impulse: V::zeros(),
                            });
                            if crate::impulse_ledger::active() {
                                let point_mm = (frames[i]*(local*p.local_p1).cast::<f64>()).coords;
                                crate::impulse_ledger::arm_template(self.rows.len()-1, crate::impulse_ledger::ArmTemplate {
                                    producer: "arm_self_native_solver",
                                    a: crate::impulse_ledger::Endpoint::arm(i, Some(m.subshape1), self.shapes[i].as_compound().is_some()),
                                    b: crate::impulse_ledger::Endpoint::arm(j, Some(m.subshape2), self.shapes[j].as_compound().is_some()),
                                    point_mm, arms_mm: [point_mm-frames[i].translation.vector, point_mm-frames[j].translation.vector],
                                    normal, gap_mm: f64::from(p.dist), speculative: false,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    pub(crate) fn audit(&self, step: usize, stage: &str) {
        for (&(i, b), pair) in &self.cache {
            if b == self.target && i >= 4 {
                pile::audit_pair(stage, step, i, b, &pair.manifolds);
            }
        }
    }
    pub fn mark_dynamic_contacts(&self, touched: &mut [bool]) {
        for row in &self.rows {
            if row.slot.1 != 0 {
                touched[row.slot.1] = true;
            }
        }
    }
    #[cfg(feature = "python")]
    pub(crate) fn frozen_local_json(&self, bodies: &[Body], contacts: &[Contact]) -> String {
        let state = serde_json::json!({"bodies": bodies, "contacts": contacts,
            "rows": &self.rows, "dq": self.dq, "paired": self.paired, "legacy": self.legacy});
        serde_json::json!({"schema": "legophys-local-constraints-v1",
            "float_encoding": "ieee754-binary64-hex", "units": "native reference-mass/mm/s",
            "limit": 256, "tolerance": "f64:3eb0c6f7a0b5ed8d", "warm_start": false,
            "state": constraint_numbers(state, true).unwrap()}).to_string()
    }
    #[cfg(feature = "python")]
    pub(crate) fn replay_local_json(&self, text: &str) -> Result<String, String> {
        if text.len() > 64 * 1024 * 1024 { return Err("constraint packet too large".into()); }
        let packet: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if packet["schema"] != "legophys-local-constraints-v1" || packet["limit"] != 256
            || packet["warm_start"] != false || packet["float_encoding"] != "ieee754-binary64-hex"
            || packet["tolerance"] != "f64:3eb0c6f7a0b5ed8d" {
            return Err("unsupported frozen constraint protocol/settings".into());
        }
        let mut state: FrozenLocalSolve = serde_json::from_value(constraint_numbers(packet["state"].clone(), false)?)
            .map_err(|e| e.to_string())?;
        if state.bodies.is_empty() || state.bodies.len() > 10000 || state.rows.len() > 100000
            || state.contacts.len() > 100000 { return Err("invalid frozen constraint population".into()); }
        if state.rows.iter().any(|r| r.slot.1 >= state.bodies.len()
            || r.normal.dot(&(r.k * r.normal)) <= 0. || r.k.trace() - r.normal.dot(&(r.k * r.normal)) <= 0.)
            || state.contacts.iter().any(|c| c.pair.iter().any(|&i| i >= state.bodies.len())) {
            return Err("invalid frozen constraint indices/effective mass".into());
        }
        // Clone only this live SAME-build template. No incoming binary snapshot
        // is accepted; sweep reads only the numeric fields replaced below.
        let mut replay: Self = bincode::deserialize(&bincode::serialize(self).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        replay.rows = state.rows;
        replay.dq = state.dq;
        replay.paired = state.paired;
        replay.legacy = state.legacy;
        let mut iterations = Vec::new();
        let residual = crate::solve_with_observer(&mut state.bodies, &mut state.contacts,
            256, 1e-6, false, |b| replay.sweep(b), |_, r| iterations.push(format!("f64:{:016x}", r.to_bits())));
        let end: serde_json::Value = serde_json::from_str(&replay.frozen_local_json(&state.bodies, &state.contacts))
            .map_err(|e| e.to_string())?;
        Ok(serde_json::json!({"end": end, "iterations": iterations,
            "residual": format!("f64:{:016x}", residual.to_bits())}).to_string())
    }
    #[cfg(feature = "python")]
    pub(crate) fn replay_prewarm_json(&self, before: &str, prepared: &str) -> Result<String, String> {
        if before.len()+prepared.len() > 64*1024*1024 { return Err("prewarm packet too large".into()); }
        let input: serde_json::Value = serde_json::from_str(before).map_err(|e| e.to_string())?;
        let input = constraint_numbers(input, false)?;
        let packet: serde_json::Value = serde_json::from_str(prepared).map_err(|e| e.to_string())?;
        if packet["schema"] != "legophys-local-constraints-v1" { return Err("unsupported numeric row schema".into()); }
        let mut state: FrozenLocalSolve = serde_json::from_value(constraint_numbers(packet["state"].clone(), false)?)
            .map_err(|e| e.to_string())?;
        state.bodies = serde_json::from_value(input["bodies"].clone()).map_err(|e| e.to_string())?;
        state.dq = serde_json::from_value(input["dq_after_motor"].clone()).map_err(|e| e.to_string())?;
        if state.bodies.is_empty() || state.bodies.len() > 10000 || state.rows.len() > 100000
            || state.rows.iter().any(|r| r.slot.1 >= state.bodies.len() || r.slot.0 >= 6)
            || state.contacts.iter().any(|c| c.pair.iter().any(|&i| i >= state.bodies.len())) {
            return Err("invalid prewarm populations/indices".into());
        }
        let touched: BTreeSet<_> = state.rows.iter().map(|r| r.slot.1).collect();
        if state.legacy || state.contacts.iter().any(|c| c.pair.iter().any(|i| touched.contains(i))) {
            return Err("prewarm replay requires the captured nonlegacy disconnected arm/pile schedule".into());
        }
        let mut replay: Self = bincode::deserialize(&bincode::serialize(self).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        replay.rows = state.rows;
        replay.dq = state.dq;
        replay.paired = state.paired;
        replay.legacy = state.legacy;
        for row in &replay.rows {
            replay.dq -= row.response.transpose()*row.impulse;
            state.bodies[row.slot.1].apply(row.arm, row.impulse);
        }
        let warmed: serde_json::Value = serde_json::from_str(&replay.frozen_local_json(&state.bodies, &state.contacts))
            .map_err(|e| e.to_string())?;
        let mut pile_curve = Vec::new();
        crate::solve_with_observer(&mut state.bodies, &mut state.contacts, 24, 1e-6,
            true, |_| 0., |_, r| pile_curve.push(format!("f64:{:016x}", r.to_bits())));
        let mut arm_curve = Vec::new();
        crate::solve_with_observer(&mut state.bodies, &mut [], 24, 1e-6,
            false, |b| replay.sweep(b), |_, r| arm_curve.push(format!("f64:{:016x}", r.to_bits())));
        let global: serde_json::Value = serde_json::from_str(&replay.frozen_local_json(&state.bodies, &state.contacts))
            .map_err(|e| e.to_string())?;
        let mut local_curve = Vec::new();
        crate::solve_with_observer(&mut state.bodies, &mut [], 256, 1e-6,
            false, |b| replay.sweep(b), |_, r| local_curve.push(format!("f64:{:016x}", r.to_bits())));
        let end: serde_json::Value = serde_json::from_str(&replay.frozen_local_json(&state.bodies, &[]))
            .map_err(|e| e.to_string())?;
        Ok(serde_json::json!({"prepared": warmed, "global_end": global,
            "local_end": end, "curves": [pile_curve, arm_curve, local_curve]}).to_string())
    }
    pub(crate) fn audit_stage(&self, step: usize, stage: &str, poses: &[Pose], bodies: &[Body], residual: Option<f64>) {
        let body = &bodies[self.target];
        let p = poses[self.target];
        let q = p.rotation.quaternion();
        println!("grasp-stage {}", serde_json::json!({
            "step": step, "stage": stage, "target": self.target,
            "pose_xyz_wxyz_m": [p.translation.x * 0.001, p.translation.y * 0.001, p.translation.z * 0.001, q.w, q.i, q.j, q.k],
            "velocity_m_s": (body.velocity * 0.001).as_slice(), "spin_rad_s": body.spin.as_slice(),
            "joints_rad": self.q.as_slice(), "joint_velocities_rad_s": self.dq.as_slice(),
            "final_local_residual_solver_units": residual
        }));
    }
    pub(crate) fn audit_slip(&self, step: usize, bodies: &[Body], residual: f64) {
        for row in &self.rows {
            let (link, b, _, _) = row.slot;
            if b != self.target || row.approach_speed > 0. {
                continue;
            }
            let n = row.normal;
            let load = n.dot(&row.impulse);
            if load < 1e-6 {
                continue;
            }
            let relative = bodies[b].speed(row.arm) - row.jac * self.dq;
            let spin = bodies[b].spin - row.angular * self.dq;
            let tangent = |x: V| (x - n * x.dot(&n)).norm();
            println!(
                "sliding {step} {link} {residual} {load} {} {} {} {} {} {}",
                tangent(row.impulse) / load,
                tangent(relative),
                relative.dot(&n),
                tangent(row.torque) / (0.5 * load),
                row.torque.dot(&n).abs() / (5. * load),
                spin.norm()
            );
        }
    }
    // Equal and opposite impulses along the line joining two witnesses
    // exert zero wrench on the brick. Only the arm contributes compliance.
    fn squeeze(&mut self) -> f64 {
        let mut residual = 0f64;
        for j in 1..self.rows.len() {
            let (before, after) = self.rows.split_at_mut(j);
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
                let mut delta = jac.dot(&self.dq) / k;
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
                self.dq -= response * delta;
                residual = residual.max(delta * delta);
            }
        }
        residual
    }
    pub fn sweep(&mut self, bodies: &mut [Body]) -> f64 {
        let mut residual = 0f64;
        if self.paired {
            residual = self.squeeze();
        }
        for r in &mut self.rows {
            let b = &mut bodies[r.slot.1];
            let v = b.speed(r.arm) - r.jac * self.dq;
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
            self.dq -= r.response.transpose() * delta;
            r.impulse = next;
            residual = residual.max(delta.norm_squared());
            if !self.legacy && r.approach_speed == 0. && r.slot.0 >= 4 && r.slot.1 != 0 {
                // MJCF condim=6: torsion and rolling radii in millimetres.
                let response = b.inverse_inertia + r.angular * r.spin_response.transpose();
                let spin = b.spin - r.angular * self.dq;
                let trial = r.torque - spin / response.trace();
                let axial = trial.dot(&n);
                let next = n * axial.clamp(-5. * load, 5. * load)
                    + (trial - n * axial).cap_magnitude(0.5 * load);
                let change = next - r.torque;
                b.spin += b.inverse_inertia * change;
                self.dq -= r.spin_response.transpose() * change;
                r.torque = next;
                residual = residual.max(change.norm_squared());
            }
        }
        residual
    }
    // Check the new geometry, not just linearized constraints from the old
    // manifolds: different faces can become active during a single step.
    pub fn project_updated_geometry(
        &mut self,
        poses: &mut [Pose],
        bodies: &mut [Body],
        changed: &mut [bool],
        geometry: &pile::Geometry,
    ) {
        if self.cache.is_empty() {
            return;
        }
        for pass in 0..8 {
            let frames = self.frames();
            let mut deepest = 0.03;
            let mut row = None;
            for (&(i, b), pair) in &self.cache {
                let shape = geometry.shape(b);
                let local = frames[i].inv_mul(&poses[b]);
                // The distance can decrease by at most the swept distance of
                // the furthest vertex in the link's local frame.
                let delta = pair.start.inv_mul(&local);
                let aabb = shape.compute_local_aabb();
                let radius = f64::from(aabb.mins.coords.abs().sup(&aabb.maxs.coords.abs()).norm());
                if delta.translation.vector.norm() + radius * delta.rotation.angle()
                    < pair.gap + deepest - 0.001
                {
                    continue;
                }
                if let Some((depth, axis, position)) =
                    deepest_contact(&self.shapes[i], shape, &local)
                {
                    if depth > deepest {
                        deepest = depth;
                        let point = frames[i] * position;
                        let normal = frames[i].rotation * axis;
                        let j = jacobians(&frames, i, point.coords * 0.001).0 * 1000.;
                        row = Some((
                            j.transpose() * normal,
                            b,
                            point - poses[b] * geometry.center(b),
                            normal,
                            i,
                            point.coords,
                        ));
                    }
                }
            }
            let Some((n, b, arm, normal, link, point)) = row else {
                break;
            };
            let direction = self
                .model
                .dynamics(&frames, self.dq)
                .0
                .try_inverse()
                .unwrap()
                * n;
            let scale = n.dot(&direction);
            if scale < 1e-12 {
                break;
            }
            // If an arm-only projection cannot clear a wedged part, distribute
            // the correction over both sides and revisit its support contacts.
            let coupled = pass >= 4 && b != 0;
            let body_response = normal.dot(&(bodies[b].response(arm) * normal));
            let arm_response = scale * BRICK_KG * 1e-6;
            let fraction = if coupled {
                arm_response / (body_response + arm_response)
            } else {
                1.
            };
            let overlap = deepest - 0.005;
            let closing = (n.dot(&self.dq) - normal.dot(&bodies[b].speed(arm))).max(0.);
            let before_q = self.q;
            let before_dq = self.dq;
            self.q -= direction * (fraction * overlap / scale);
            self.dq -= direction * (fraction * closing / scale);
            if crate::impulse_ledger::active() {
                crate::impulse_ledger::joint_change("arm_postintegration_geometric_stabilization",
                    Some(crate::impulse_ledger::Endpoint::arm(link, None, self.shapes[link].as_compound().is_some())),
                    Some(crate::impulse_ledger::Endpoint::body(b, None, geometry.shape(b).as_compound().is_some())),
                    None, (self.q-before_q).into(), (self.dq-before_dq).into(), coupled);
            }
            if coupled {
                let shift = normal * (overlap / (body_response + arm_response));
                let center = geometry.center(b);
                let com = poses[b] * center + shift * bodies[b].inverse_mass;
                poses[b].rotation =
                    UnitQuaternion::from_scaled_axis(bodies[b].inverse_inertia * arm.cross(&shift))
                        * poses[b].rotation;
                poses[b].translation.vector = com.coords - poses[b].rotation * center.coords;
                bodies[b].apply(arm, normal * (closing / (body_response + arm_response)));
                if crate::impulse_ledger::active() {
                    let mut body = crate::impulse_ledger::Endpoint::body(b, None, geometry.shape(b).as_compound().is_some());
                    body.moment_reference = "com_at_constraint_evaluation_before_geometric_correction";
                    crate::impulse_ledger::pose("arm_coupled_body_geometric_correction",
                        crate::impulse_ledger::Endpoint::body(b, None, false),
                        shift*bodies[b].inverse_mass, bodies[b].inverse_inertia*arm.cross(&shift));
                    crate::impulse_ledger::pair("arm_coupled_body_velocity_repair", "velocity_repair",
                        crate::impulse_ledger::Endpoint::arm(link, None, self.shapes[link].as_compound().is_some()),
                        body, point, [point-frames[link].translation.vector, arm], normal, -deepest, false,
                        normal*(closing/(body_response+arm_response)), V::zeros());
                }
                changed[b] = true;
            }
            for i in 0..6 {
                let [lo, hi] = self.model.limits[i];
                let before = self.q[i];
                self.q[i] = self.q[i].clamp(lo, hi);
                if crate::impulse_ledger::active() && self.q[i] != before {
                    let mut delta = [0.;6];
                    delta[i] = self.q[i]-before;
                    crate::impulse_ledger::joint_change("arm_postprojection_joint_limit_position_clamp",
                        None, None, Some(i), delta, [0.;6], false);
                }
            }
        }
    }
    pub fn integrate(&mut self, dt: f64, bodies: &[Body], corrections: &[V], project: bool) {
        // Solve the linearized end-of-step nonpenetration inequalities
        // against the pile's predicted positions, in the arm inertia metric.
        let mut shift = Q::zeros();
        if project {
            for _ in 0..24 {
                let mut violation = 0f64;
                for (row_index, row) in self.rows.iter().enumerate() {
                    let b = row.slot.1;
                    let direction = row.response.transpose() * row.normal;
                    let effective = row.normal.dot(&(row.jac * direction));
                    if effective <= 1e-14 {
                        continue;
                    }
                    let closing = row
                        .normal
                        .dot(&(row.jac * self.dq - bodies[b].speed(row.arm)))
                        - row.approach_speed;
                    if closing > 0. {
                        let before_dq = self.dq;
                        self.dq -= direction * (closing / effective);
                        if crate::impulse_ledger::active() {
                            crate::impulse_ledger::joint_from_row(row_index, "arm_linearized_velocity_stabilization",
                                [0.;6], (self.dq-before_dq).into());
                        }
                        violation = violation.max(closing * dt);
                    }
                    let predicted = (bodies[b].speed(row.arm) - row.jac * self.dq) * dt
                        + if b == 0 { V::zeros() } else { corrections[b] };
                    let excess = -row.gap - 0.005 - row.normal.dot(&(predicted - row.jac * shift));
                    if excess <= 1e-6 {
                        continue;
                    }
                    shift -= direction * (excess / effective);
                    violation = violation.max(excess);
                }
                if violation < 1e-5 {
                    break;
                }
            }
        }
        for (row_index, r) in self.rows.iter().enumerate() {
            if crate::impulse_ledger::active() {
                crate::impulse_ledger::arm_final(row_index, r.impulse, r.torque);
            }
            let (i, b, m, p) = r.slot;
            if let Some(driver) = &mut self.external {
                if i == 5 {
                    let factor = BRICK_KG * 1e-6 / dt;
                    let j = r.jac.column(5);
                    let normal = r.normal * r.normal.dot(&r.impulse);
                    driver.balance[4] -= factor * j.dot(&normal);
                    driver.balance[5] -= factor * j.dot(&(r.impulse - normal));
                    driver.balance[6] -= factor * r.angular.column(5).dot(&r.torque);
                    driver.balance[7] += factor * 1000. * r.impulse.dot(&r.normal);
                    driver.balance[8] +=
                        factor * 1000. * r.impulse.dot(&r.normal) * j.dot(&r.normal).abs();
                }
            }
            if i >= 6 {
                continue;
            }
            self.cache.get_mut(&(i, b)).unwrap().manifolds[m].points[p].data = r.impulse;
        }
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::arm_finish_pass(self.rows.len());
        }
        for i in 0..6 {
            let [lo, hi] = self.model.limits[i];
            let before_q = self.q[i];
            let before_dq = self.dq[i];
            let next = self.q[i] + dt * self.dq[i] + shift[i];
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
                    crate::impulse_ledger::joint_change("arm_joint_position_correction_or_limit",
                        None, None, Some(i), q, dq, false);
                }
            }
        }
    }
}
