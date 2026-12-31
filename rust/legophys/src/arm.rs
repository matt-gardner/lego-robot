use super::*;
use rapier3d::{
    na::{Isometry3, Quaternion, UnitQuaternion},
    parry::{
        query::{ContactManifold, DefaultQueryDispatcher},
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
