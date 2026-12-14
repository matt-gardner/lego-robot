use super::*;
use rapier3d::na::{SMatrix, SVector};
pub type Q = SVector<f64, 6>;
pub type Mass = SMatrix<f64, 6, 6>;
pub type Jacobian = SMatrix<f64, 3, 6>;

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Link {
    mass: f64,
    center: V,
    tensor: M,
}

impl Link {
    pub(super) fn read(body: Node) -> Self {
        let n = body
            .children()
            .find(|n| n.has_tag_name("inertial"))
            .unwrap();
        let [a, b, c, d, e, f] = values(n, "fullinertia");
        let mut link = Self {
            mass: values::<1>(n, "mass")[0],
            center: V::from(values::<3>(n, "pos")),
            tensor: M::new(a, d, e, d, b, f, e, f, c),
        };
        if body
            .children()
            .any(|n| n.attribute("name") == Some("camera_mount"))
        {
            // Canonical MuJoCo-compiled mesh + PCB inertial, in the gripper frame.
            let rot = UnitQuaternion::new_normalize(Quaternion::new(
                0.60231917,
                0.36712719,
                -0.36399354,
                0.60822525,
            ))
            .to_rotation_matrix();
            let offset = V::new(-0.00094002, 0.05117137, -0.03648129) - link.center;
            let camera = 0.013444;
            let reduced = camera * link.mass / (camera + link.mass);
            link.tensor += rot
                * M::from_diagonal(&V::new(5.42903421e-6, 4.24360686e-6, 1.37305579e-6))
                * rot.inverse()
                - offset.cross_matrix() * offset.cross_matrix() * reduced;
            link.mass += camera;
            link.center += offset * (camera / link.mass);
        }
        link
    }
}

pub fn jacobians(frames: &[Pose; 6], i: usize, point_m: V) -> (Jacobian, Jacobian) {
    let mut jv = Jacobian::zeros();
    let mut jw = Jacobian::zeros();
    for j in 0..=i {
        let z = frames[j].rotation * V::z();
        jw.set_column(j, &z);
        jv.set_column(
            j,
            &z.cross(&(point_m - frames[j].translation.vector * 0.001)),
        );
    }
    (jv, jw)
}

impl Arm {
    /// Generalized inertia and bias in SI. Propagate accelerations at zero qdd.
    pub fn dynamics(&self, frames: &[Pose; 6], dq: Q) -> (Mass, Q) {
        let mut mass = Mass::identity() * self.armature;
        let mut bias = Q::zeros();
        let mut omega = V::zeros();
        let mut alpha = V::zeros();
        let mut acc = V::z() * 9.81;
        let mut parent = V::zeros();
        for (i, link) in self.inertials.iter().enumerate() {
            let origin = frames[i].translation.vector * 0.001;
            let r = origin - parent;
            acc += alpha.cross(&r) + omega.cross(&omega.cross(&r));
            parent = origin;
            let rot = frames[i].rotation.to_rotation_matrix();
            let rate = rot * V::z() * dq[i];
            alpha += omega.cross(&rate);
            omega += rate;
            let offset = rot * link.center;
            let inertia = rot * link.tensor * rot.inverse();
            let (jv, jw) = jacobians(frames, i, origin + offset);
            mass += jv.transpose() * jv * link.mass + jw.transpose() * inertia * jw;
            let force =
                (acc + alpha.cross(&offset) + omega.cross(&omega.cross(&offset))) * link.mass;
            let torque = inertia * alpha + omega.cross(&(inertia * omega));
            bias += jv.transpose() * force + jw.transpose() * torque;
        }
        (mass, bias)
    }
    pub(super) fn check_dynamics(&self) {
        let frames = self.frames([0.2, -0.3, 0.4, -0.5, 0.6, 0.1]);
        let dq = Q::new(0.4, -0.2, 0.1, 0.3, -0.1, 0.2);
        let (mass, bias) = self.dynamics(&frames, dq);
        let momentum = Q::new(
            0.01579327,
            -0.00647694,
            0.00269991,
            0.00836334,
            -0.00278079,
            0.00558059,
        );
        let reference = Q::new(
            -0.00082722,
            -0.43650105,
            -0.4729972,
            -0.12031555,
            -0.00668675,
            0.00271397,
        );
        assert!(
            (mass * dq - momentum).amax() < 1e-8,
            "momentum {:?}",
            mass * dq
        );
        assert!((bias - reference).amax() < 1e-8, "bias {bias:?}");
    }
}
