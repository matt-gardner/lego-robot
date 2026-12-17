use super::*;
use rapier3d::{
    na::{Isometry3, Quaternion, UnitQuaternion},
    parry::{
        query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher},
        shape::SharedShape,
    },
};
use roxmltree::Node;
type Pose = Isometry3<f64>;
pub(crate) mod coupled;
pub(crate) mod seam;
pub(crate) mod dynamics;
pub(crate) mod kinematics;
pub mod revolute;
pub(super) mod dry_friction;
use dynamics::Link;
fn values<const N: usize>(n: Node, key: &str) -> [f64; N] {
    n.attribute(key)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}
fn frame(n: Node) -> Pose {
    let [w, x, y, z] = values(n, "quat");
    Pose::from_parts(
        (V::from(values::<3>(n, "pos")) * 1000.).into(),
        UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
    )
}
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
pub struct Arm {
    inertials: [Link; 6],
    links: [Pose; 6],
    limits: [[f64; 2]; 6],
    pads: [(Pose, SharedShape); 2],
    kp: f64,
    kv: f64,
    /// Passive joint damping (Nm s/rad), already included in `kv` (legacy
    /// clamped explicit PD). Used separately only by LEGOPHYS_SERVO_IMPLICIT.
    /// (Adds a field: snapshots of arm worlds from older builds no longer restore.)
    damping: f64,
    torque: f64,
    armature: f64,
    frictionloss: f64,
    /// Servo firmware dead zone (rad): |goal - q| at or below it gives no position torque. 0 = off (old files).
    /// MJCF <custom><numeric name="legophys_servo_deadband_rad">; off-switch LEGOPHYS_NO_SERVO_DEADBAND.
    #[cfg_attr(feature = "python", serde(default))]
    servo_deadband: f64,
    /// Servo firmware target rate limit (rad/s): the internal target moves toward the commanded goal at most this
    /// fast (BAM STS3215 q_target_smooth). 0 = off. MJCF <custom><numeric
    /// name="legophys_servo_max_target_velocity_rad_s">; off-switch LEGOPHYS_NO_SERVO_SLEW.
    #[cfg_attr(feature = "python", serde(default))]
    servo_max_target_velocity: f64,
    /// Per-joint torque limit (N m) where an actuator overrides the class forcerange (LeRobot SO-101 follower writes
    /// the gripper's Max_Torque_Limit = 500 (50%) / Protection_Current 250: gripper 1.47 N m). None = class value.
    #[cfg_attr(feature = "python", serde(default))]
    joint_torque: Option<[f64; 6]>,
    /// Sliding friction coefficient of the gripper links' (fixed jaw = link 4, moving jaw = link 5) contacts with
    /// parts: the first value of the MJCF `collision_gripper` default class `friction` (Menagerie "1 5e-3 5e-4").
    /// Absent = 1.0 (the value previously hard-coded in the arm row caps). Other links keep 1.0.
    #[cfg_attr(feature = "python", serde(default = "unit_friction"))]
    gripper_friction: f64,
}
#[cfg(feature = "python")]
fn unit_friction() -> f64 { 1. }
impl Arm {
    /// Sliding friction coefficient of link `link`'s contact rows (see `gripper_friction`).
    pub fn contact_friction(&self, link: usize) -> f64 {
        if link >= 4 { self.gripper_friction } else { 1. }
    }
    pub fn load(xml: &str) -> Self {
        let doc = roxmltree::Document::parse(xml).unwrap();
        let named = |name: &str| {
            doc.descendants()
                .find(|n| n.attribute("name") == Some(name))
                .unwrap()
        };
        let joints: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("joint") && n.attribute("type") == Some("hinge"))
            .collect();
        assert_eq!(joints.len(), 6);
        let defaults = doc
            .descendants()
            .find(|n| n.has_tag_name("default") && n.attribute("class") == Some("sts3215"))
            .unwrap();
        let motor = defaults
            .children()
            .find(|n| n.has_tag_name("position"))
            .unwrap();
        let joint = defaults
            .children()
            .find(|n| n.has_tag_name("joint"))
            .unwrap();
        let frictionloss:f64=joint.attribute("frictionloss").map(|v|v.parse().unwrap()).unwrap_or(0.);
        let custom = |name: &str| -> f64 {
            let v = doc.descendants().find(|n| n.has_tag_name("numeric") && n.attribute("name") == Some(name))
                .and_then(|n| n.attribute("data")).map(|d| d.trim().parse::<f64>().unwrap()).unwrap_or(0.);
            assert!(v.is_finite() && v >= 0., "invalid {name}");
            v
        };
        assert!(frictionloss.is_finite() && frictionloss>=0.,"invalid joint dry-friction bound");
        assert!(joints.iter().all(|j|j.attribute("frictionloss").is_none_or(|v|v.parse::<f64>().unwrap()==frictionloss)),
            "per-joint dry-friction override unsupported by canonical six-hinge loader");
        Self {
            inertials: std::array::from_fn(|i| Link::read(joints[i].parent().unwrap())),
            links: std::array::from_fn(|i| {
                assert_eq!(values::<3>(joints[i], "axis"), [0., 0., 1.]);
                frame(joints[i].parent().unwrap())
            }),
            limits: std::array::from_fn(|i| values(joints[i], "range")),
            pads: ["fixed_jaw_box4", "moving_jaw_box2"].map(|name| {
                let pad = named(name);
                let [x, y, z] = values::<3>(pad, "pos").map(|a| a * 1000.);
                let [a, b, c] = values::<3>(pad, "size").map(|a| (a * 1000.) as f32);
                (Pose::translation(x, y, z), SharedShape::cuboid(a, b, c))
            }),
            kp: values::<1>(motor, "kp")[0],
            kv: values::<1>(motor, "kv")[0] + values::<1>(joint, "damping")[0],
            damping: values::<1>(joint, "damping")[0],
            torque: values::<2>(motor, "forcerange")[1],
            armature: values::<1>(joint, "armature")[0],
            frictionloss,
            servo_deadband: custom("legophys_servo_deadband_rad"),
            servo_max_target_velocity: custom("legophys_servo_max_target_velocity_rad_s"),
            joint_torque: {
                let class = values::<2>(motor, "forcerange")[1];
                let per: [f64; 6] = std::array::from_fn(|i| {
                    let name = joints[i].attribute("name").unwrap_or("");
                    doc.descendants()
                        .find(|n| n.has_tag_name("position") && n.attribute("joint") == Some(name))
                        .and_then(|n| n.attribute("forcerange"))
                        .map(|v| { let r: Vec<f64> = v.split_whitespace().map(|x| x.parse().unwrap()).collect(); r[1] })
                        .unwrap_or(class)
                });
                assert!(per.iter().all(|t| t.is_finite() && *t > 0.), "invalid actuator forcerange");
                if per.iter().all(|t| *t == class) { None } else { Some(per) }
            },
            gripper_friction: {
                let mu = doc.descendants()
                    .find(|n| n.has_tag_name("default") && n.attribute("class") == Some("collision_gripper"))
                    .and_then(|d| d.children().find(|n| n.has_tag_name("geom")))
                    .and_then(|g| g.attribute("friction"))
                    .map(|v| v.split_whitespace().next().unwrap().parse::<f64>().unwrap())
                    .unwrap_or(1.);
                assert!(mu.is_finite() && mu >= 0., "invalid collision_gripper friction");
                mu
            },
        }
    }
    /// Torque limit of joint `i` (N m): the actuator's own forcerange, else the sts3215 class value.
    pub(crate) fn torque_limit(&self, i: usize) -> f64 {
        self.joint_torque.map_or(self.torque, |t| t[i])
    }
    pub fn limits(&self) -> [[f64; 2]; 6] {
        self.limits
    }
    pub fn frames(&self, q: [f64; 6]) -> [Pose; 6] {
        let mut p = Pose::identity();
        std::array::from_fn(|i| {
            let [lo, hi] = self.limits[i];
            p = p * self.links[i] * Pose::rotation(V::z() * q[i].clamp(lo, hi));
            p
        })
    }
}

pub fn test_grasp(xml: &str, shape: SharedShape) {
    let arm = Arm::load(xml);
    arm.check_dynamics();
    for friction in [1., 0.] {
        grasp(&arm, &shape, friction);
    }
}
fn grasp(arm: &Arm, shape: &SharedShape, friction: f64) {
    let reference = arm.frames([0.2, -0.3, 0.4, -0.5, 0.6, 0.1])[5];
    assert!(
        (reference.translation.vector - V::new(273.01831, -20.51626, 263.80756)).norm() < 0.00002
    );
    let dt = 0.001;
    let mut q = [0., -0.5, 0.5, std::f64::consts::FRAC_PI_2, 0., 0.012];
    let mut dq = [0.; 6];
    let start = arm.frames(q)[4];
    let mut brick = start
        * Pose::translation(0., 0., -94.)
        * Pose::rotation(V::z() * std::f64::consts::FRAC_PI_2);
    let z0 = brick.translation.z;
    let properties = shape.mass_properties(1.);
    let center = properties.local_com.cast::<f64>();
    let inertia =
        (properties.reconstruct_inverse_inertia_matrix() * properties.mass()).cast::<f64>();
    let table = SharedShape::cuboid(400., 400., 10.);
    let floor = Pose::translation(0., 0., z0 - 19.6);
    let mut bodies = [0., 0., 0., 1.].map(|inverse_mass| Body {
        velocity: V::zeros(),
        spin: V::zeros(),
        inverse_mass,
        inverse_inertia: M::zeros(),
    });
    let mut manifolds: [Vec<ContactManifold<(), V>>; 3] = Default::default();
    let mut spaces = Default::default();
    let spaces: &mut [Option<rapier3d::parry::query::ContactManifoldsWorkspace>; 3] = &mut spaces;
    let mut held = Pose::identity();
    let mut slip = 0f64;
    let mut depth = 0f32;
    for step in 0..12000 {
        let frames = arm.frames(q);
        let u = ((step as f64 - 500.) / 1500.).clamp(0., 1.);
        let lift = 0.32 * u * u * (3. - 2. * u);
        let close = 0.012 - 0.014 * (step as f64 / 400.).min(1.);
        let target = [0., -0.5 - lift, 0.5, std::f64::consts::FRAC_PI_2, 0., close];
        let mut next = q;
        for i in 0..6 {
            let torque =
                (arm.kp * (target[i] - q[i]) - arm.kv * dq[i]).clamp(-arm.torque_limit(i), arm.torque_limit(i));
            dq[i] += dt * torque / arm.armature;
            next[i] += dt * dq[i];
        }
        let future = arm.frames(next);
        for i in 0..2 {
            bodies[i].velocity =
                (future[4 + i].translation.vector - frames[4 + i].translation.vector) / dt;
            bodies[i].spin =
                (future[4 + i].rotation * frames[4 + i].rotation.inverse()).scaled_axis() / dt;
        }
        let axis = frames[5].rotation * V::z();
        bodies[1].inverse_inertia = axis * axis.transpose() * (0.00267006731413e-6 / arm.armature);
        let free_spin = bodies[1].spin;
        bodies[3].velocity.z -= 9810. * dt;
        let r = brick.rotation.to_rotation_matrix();
        bodies[3].inverse_inertia = r * inertia * r.inverse();
        let mut contacts = Vec::new();
        let mut slots = Vec::new();
        for i in 0..3 {
            let (pose, geom, origin) = if i == 2 {
                (floor, &table, floor.translation.vector)
            } else {
                (
                    frames[4 + i] * arm.pads[i].0,
                    &arm.pads[i].1,
                    frames[4 + i].translation.vector,
                )
            };
            DefaultQueryDispatcher
                .contact_manifolds(
                    &pose.inv_mul(&brick).cast(),
                    geom.as_ref(),
                    shape.as_ref(),
                    0.01,
                    &mut manifolds[i],
                    &mut spaces[i],
                )
                .unwrap();
            for (j, m) in manifolds[i].iter().enumerate() {
                for (k, p) in m.points.iter().enumerate() {
                    if p.dist > 0.005 {
                        continue;
                    }
                    depth = depth.max(-p.dist);
                    let point = pose * p.local_p1.cast::<f64>();
                    contacts.push(Contact {
                        pair: [i, 3],
                        arms: [point.coords - origin, point - brick * center],
                        normal: (pose.rotation * m.local_n1.cast::<f64>()).normalize(),
                        friction: if i == 2 { 1. } else { friction },
                        impulse: p.data,
                        bias: 0.,
                        warm: None,
                    });
                    slots.push((i, j, k));
                }
            }
        }
        solve(&mut bodies, &mut contacts, 100, 1e-7);
        for (c, (i, j, k)) in contacts.iter().zip(slots) {
            manifolds[i][j].points[k].data = c.impulse;
        }
        dq[5] += axis.dot(&(bodies[1].spin - free_spin));
        next[5] = q[5] + dt * dq[5];
        q = next;
        let com = brick * center + bodies[3].velocity * dt;
        brick.rotation = UnitQuaternion::from_scaled_axis(bodies[3].spin * dt) * brick.rotation;
        brick.translation.vector = com.coords - brick.rotation * center.coords;
        let relative = future[4].inv_mul(&brick);
        if step == 500 {
            held = relative;
        }
        if step > 500 {
            slip = slip.max(held.inv_mul(&relative).translation.vector.norm());
        }
    }
    println!(
        "mu {friction} lift {} mm slip {} mm depth {} mm jaw {}",
        brick.translation.z - z0,
        slip,
        depth,
        q[5]
    );
    if friction == 0. {
        assert!(brick.translation.z - z0 < 1.);
    } else {
        assert!(brick.translation.z - z0 > 30. && slip < 0.1);
    }
}

#[cfg(test)]
mod gripper_friction_tests {
    use super::Arm;
    const SO101: &str = "/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml";

    /// Jaw sliding friction comes from the MJCF collision_gripper class (Menagerie "1 5e-3 5e-4" -> 1, the value the
    /// arm row caps previously hard-coded); an edited class value applies to the gripper links (4, 5) only, and a
    /// missing attribute keeps 1.
    #[test]
    fn gripper_friction_is_read_from_the_collision_gripper_class() {
        let xml = std::fs::read_to_string(SO101).unwrap();
        let stock = Arm::load(&xml);
        assert!((0..6).all(|l| stock.contact_friction(l) == 1.));
        let half = Arm::load(&xml.replace("friction=\"1 5e-3 5e-4\"", "friction=\"0.5 5e-3 5e-4\""));
        assert_eq!([0, 1, 2, 3, 4, 5].map(|l| half.contact_friction(l)), [1., 1., 1., 1., 0.5, 0.5]);
        let absent = Arm::load(&xml.replace("friction=\"1 5e-3 5e-4\"", ""));
        assert!((0..6).all(|l| absent.contact_friction(l) == 1.));
    }
}
