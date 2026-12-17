use super::*;
use rapier3d::na::{SMatrix, SVector};
pub type Q = SVector<f64, 6>;
pub type Mass = SMatrix<f64, 6, 6>;
pub type Jacobian = SMatrix<f64, 3, 6>;
#[cfg(test)]
#[path = "reference_hinge_n6.rs"]
mod reference_hinge_n6;

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
pub(super) struct Link {
    mass: f64,
    center: V,
    tensor: M,
}

impl Link {
    pub(super) fn explicit(mass: f64, center: V, tensor: M) -> Self {
        Self { mass, center, tensor }
    }
    #[cfg(any(test, feature = "python"))]
    fn validate_compiled(&self, mass: f64, center: V, tensor: M) -> Result<(), String> {
        if !mass.is_finite() || !center.iter().chain(tensor.iter()).all(|v| v.is_finite()) {
            return Err("nonfinite mass properties".into());
        }
        let mass_error = (self.mass - mass).abs();
        let center_error = (self.center - center).amax();
        let tensor_error = (self.tensor - tensor).amax();
        // The native camera constants are rounded compiled values. Tolerate
        // their nanometre/roundoff differences, not materially new payloads.
        if mass_error > 1e-10 || center_error > 1e-8 || tensor_error > 1e-11 {
            return Err(format!(
                "mass delta={mass_error:e} kg, COM delta={center_error:e} m, inertia delta={tensor_error:e} kg*m^2"
            ));
        }
        Ok(())
    }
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

#[cfg(test)]
mod inertia_guard_tests {
    use super::*;

    #[test]
    fn accepts_roundoff_but_rejects_mass_center_tensor_and_nonfinite_changes() {
        let link = Link {
            mass: 0.1,
            center: V::new(0.01, 0.02, 0.03),
            tensor: M::identity() * 1e-5,
        };
        assert!(link
            .validate_compiled(link.mass, link.center, link.tensor)
            .is_ok());
        assert!(link
            .validate_compiled(
                link.mass + 1e-12,
                link.center + V::repeat(1e-10),
                link.tensor + M::identity() * 1e-13
            )
            .is_ok());
        assert!(link
            .validate_compiled(0.101, link.center, link.tensor)
            .is_err());
        assert!(link
            .validate_compiled(link.mass, link.center + V::x() * 1e-6, link.tensor)
            .is_err());
        assert!(link
            .validate_compiled(link.mass, link.center, link.tensor + M::identity() * 1e-9)
            .is_err());
        assert!(link
            .validate_compiled(f64::NAN, link.center, link.tensor)
            .is_err());
        let mut bad = link.tensor;
        bad[(0, 1)] = f64::INFINITY;
        assert!(link.validate_compiled(link.mass, link.center, bad).is_err());
        assert!(link
            .validate_compiled(link.mass, V::repeat(f64::NAN), link.tensor)
            .is_err());
    }
}

pub fn jacobians(frames: &[Pose; 6], i: usize, point_m: V) -> (Jacobian, Jacobian) {
    chain_jacobians(frames, &[V::z(); 6], i, point_m)
}
fn chain_jacobians<const N: usize>(frames: &[Pose; N], axes: &[V; N], i: usize, point_m: V)
    -> (SMatrix<f64,3,N>, SMatrix<f64,3,N>) {
    let mut jv = SMatrix::<f64,3,N>::zeros();
    let mut jw = SMatrix::<f64,3,N>::zeros();
    for j in 0..=i {
        let z = frames[j].rotation * axes[j];
        jw.set_column(j, &z);
        jv.set_column(
            j,
            &z.cross(&(point_m - frames[j].translation.vector * 0.001)),
        );
    }
    (jv, jw)
}

/// Shared actual articulation arithmetic; N6 retains original operation order.
/// Frames are native millimetres, mass/tensor/COM/bias are SI, gravity is -9.81z.
pub(super) fn chain_dynamics<const N: usize>(inertials: &[Link;N], frames: &[Pose;N],
    axes: &[V;N], dq: SVector<f64,N>, armature: f64) -> (SMatrix<f64,N,N>, SVector<f64,N>) {
    let mut mass = SMatrix::<f64,N,N>::identity() * armature;
    let mut bias = SVector::<f64,N>::zeros();
    let mut omega = V::zeros();
    let mut alpha = V::zeros();
    let mut acc = V::z() * 9.81;
    let mut parent = V::zeros();
    for (i, link) in inertials.iter().enumerate() {
        let origin = frames[i].translation.vector * 0.001;
        let r = origin - parent;
        acc += alpha.cross(&r) + omega.cross(&omega.cross(&r));
        parent = origin;
        let rot = frames[i].rotation.to_rotation_matrix();
        let rate = rot * axes[i] * dq[i];
        alpha += omega.cross(&rate);
        omega += rate;
        let offset = rot * link.center;
        let inertia = rot * link.tensor * rot.inverse();
        let (jv, jw) = chain_jacobians(frames, axes, i, origin + offset);
        mass += jv.transpose() * jv * link.mass + jw.transpose() * inertia * jw;
        let force =
            (acc + alpha.cross(&offset) + omega.cross(&omega.cross(&offset))) * link.mass;
        let torque = inertia * alpha + omega.cross(&(inertia * omega));
        bias += jv.transpose() * force + jw.transpose() * torque;
    }
    (mass, bias)
}
pub(super) fn velocity_kick<const N: usize>(dq: &mut SVector<f64,N>, inv: SMatrix<f64,N,N>,
    motor: SVector<f64,N>, bias: SVector<f64,N>, dt: f64) {
    *dq += inv * (motor - bias) * dt;
}
pub(super) fn coordinate_drift(q: f64, dq: f64, dt: f64, shift: f64) -> f64 {
    q + dt * dq + shift
}

impl Arm {
    #[cfg(test)]
    pub(crate) fn reference_with_friction(mut self, bound:f64) -> Self {
        assert!(bound.is_finite() && bound>=0.);self.frictionloss=bound;self
    }
    #[cfg(test)]
    pub(crate) fn reference_friction_bound(&self)->f64 {self.frictionloss}
    // Legacy authored ZERO-friction fixture metadata, not current engine scope
    // or a native World snapshot. Callers must explicitly author zero friction.
    #[cfg(test)]
    pub(crate) fn reference_fixture(&self) -> serde_json::Value {
        assert_eq!(self.frictionloss,0.,"legacy fixture excludes dry friction; explicit test-only selection required");
        serde_json::json!({
            "links": self.inertials.iter().zip(self.links.iter()).map(|(i,p)| {
                let q = p.rotation.quaternion();
                serde_json::json!({"mass_kg":i.mass,"com_m":i.center.as_slice(),
                    "tensor_kg_m2":(0..3).map(|r|(0..3).map(|c|i.tensor[(r,c)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
                    "pos_m":(p.translation.vector*0.001).as_slice(),"quat_wxyz":[q.w,q.i,q.j,q.k]})
            }).collect::<Vec<_>>(),
            "limits_rad":self.limits,"kp_Nm_per_rad":self.kp,
            "damping_Nm_s_per_rad":self.kv,"torque_limit_Nm":self.torque,
            "armature_kg_m2":self.armature,"frictionloss_Nm":0.0,
            "canonical_dry_friction_unsupported_Nm":0.052,
            "proxy_sphere_radius_m":0.001})
    }

    #[cfg(feature = "python")]
    pub(crate) fn validate_compiled_inertials(
        &self,
        compiled: &[(f64, V, M); 6],
    ) -> Result<(), String> {
        for (i, (link, &(mass, center, tensor))) in self.inertials.iter().zip(compiled).enumerate()
        {
            link.validate_compiled(mass, center, tensor)
                .map_err(|e| format!("compiled arm inertia mismatch at link {i}: {e}"))?;
        }
        Ok(())
    }
    /// Generalized inertia and bias in SI. Propagate accelerations at zero qdd.
    pub fn dynamics(&self, frames: &[Pose; 6], dq: Q) -> (Mass, Q) {
        chain_dynamics(&self.inertials, frames, &[V::z();6], dq, self.armature)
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
