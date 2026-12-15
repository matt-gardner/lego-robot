//! Genuine one-coordinate, fixed-anchor revolute body API.
//!
//! This narrow engine API shares the actual articulated mass/bias, velocity-kick
//! and coordinate-drift core with the six-axis Robot. It is not a six-coordinate
//! embedding. Gravity is the engine's existing -9.81 world z m/s². No contacts,
//! limits, controller, torque clamp or runtime adoption is implied. Dry friction
//! is a separate passive force-bound constraint, qualified without contacts.
use super::{dynamics::{self, Link}, Pose, V, M};
use rapier3d::na::{SMatrix, SVector};

/// Explicit SI properties at q=0; fixed joint origin/world frame is identity.
#[derive(Clone, Debug)]
pub struct RevoluteSpec {
    pub mass_kg: f64,
    pub com_m: [f64;3],
    /// Full symmetric inertia about COM, in the unrotated body frame.
    pub tensor_kg_m2: [[f64;3];3],
    pub axis: [f64;3],
    pub armature_kg_m2: f64,
    pub damping_nm_s_per_rad: f64,
    pub frictionloss_nm: f64,
}

pub struct RevoluteJoint {
    inertials: [Link;1],
    axis: V,
    armature: f64,
    damping: f64,
    frictionloss: f64,
    q: f64,
    dq: f64,
}
impl RevoluteJoint {
    pub fn new(spec: RevoluteSpec, q_rad: f64, dq_rad_s: f64) -> Result<Self,String> {
        if !spec.mass_kg.is_finite() || spec.mass_kg<=0.
            || !spec.com_m.iter().chain(spec.axis.iter()).chain(spec.tensor_kg_m2.iter().flatten())
                .chain([&q_rad,&dq_rad_s,&spec.armature_kg_m2,&spec.damping_nm_s_per_rad,&spec.frictionloss_nm]).all(|x|x.is_finite())
            || spec.armature_kg_m2<0. || spec.damping_nm_s_per_rad<0. || spec.frictionloss_nm<0. {
            return Err("nonfinite or invalid mass/state/armature/damping".into());
        }
        let axis=V::from(spec.axis);
        if (axis.norm_squared()-1.).abs()>1e-12 {
            return Err("axis must be unit length; no implicit axis rescaling".into());
        }
        let tensor=M::from_fn(|r,c|spec.tensor_kg_m2[r][c]);
        if (tensor-tensor.transpose()).amax()>1e-16 || tensor.cholesky().is_none() {
            return Err("full COM tensor must be symmetric positive definite".into());
        }
        let eigen=tensor.symmetric_eigen().eigenvalues;
        let sum=eigen.sum();
        if eigen.iter().any(|e|2.*e>sum+sum.abs()*1e-12) {
            return Err("full tensor violates physical principal-moment triangle inequality".into());
        }
        Ok(Self{inertials:[Link::explicit(spec.mass_kg,V::from(spec.com_m),tensor)],
            axis,armature:spec.armature_kg_m2,damping:spec.damping_nm_s_per_rad,
            frictionloss:spec.frictionloss_nm,q:q_rad,dq:dq_rad_s})
    }
    pub fn state(&self) -> (f64,f64) { (self.q,self.dq) }
    /// Pure current-state mass/bias evaluation, kg m² and Nm respectively.
    pub fn inertia_and_bias(&self) -> (f64,f64) {
        let frames=[Pose::rotation(self.axis*self.q)];
        let (mass,bias)=dynamics::chain_dynamics(&self.inertials,&frames,&[self.axis],
            SVector::<f64,1>::from([self.dq]),self.armature);
        (mass[(0,0)],bias[0])
    }
    /// One actual velocity-first engine step. Input is open-loop Nm, no feedforward.
    /// Damping is -damping*dq evaluated BEFORE the kick; dry friction is passive
    /// and force-bounded independently of torque input (no actuator clamp here).
    pub fn step(&mut self, torque_nm: f64, dt_s: f64) -> Result<(),String> {
        if !torque_nm.is_finite() || !dt_s.is_finite() || dt_s<=0. {
            return Err("invalid torque or timestep".into());
        }
        let (mass,bias)=self.inertia_and_bias();
        if !mass.is_finite() || mass<=0. || !bias.is_finite() {
            return Err("invalid articulated mass or bias".into());
        }
        let mut dq=SVector::<f64,1>::from([self.dq]);
        super::dry_friction::kick(&mut dq,SMatrix::<f64,1,1>::from_element(1./mass),
            SVector::from([torque_nm-self.damping*self.dq]),SVector::from([bias]),dt_s,[self.frictionloss])?;
        let q=dynamics::coordinate_drift(self.q,dq[0],dt_s,0.);
        if !q.is_finite() || !dq[0].is_finite() { return Err("nonfinite revolute state".into()); }
        self.q=q;self.dq=dq[0];Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture()->RevoluteSpec {
        RevoluteSpec{mass_kg:0.125,com_m:[0.,0.,-0.125],
            tensor_kg_m2:[[0.0006535847981770834,0.,0.],[0.,0.0006535847981770834,0.],[0.,0.,0.000005086263020833333]],
            axis:[0.,1.,0.],armature_kg_m2:0.,damping_nm_s_per_rad:0.,frictionloss_nm:0.}
    }
    #[test]
    fn pure_revolute_mass_gravity_fulltensor_and_validation() {
        // Static algebra only: NEVER step or evolve a trajectory in PURE.
        let spec=fixture();let joint=RevoluteJoint::new(spec.clone(),0.3,0.).unwrap();
        let (mass,bias)=joint.inertia_and_bias();
        let expected=spec.tensor_kg_m2[1][1]+spec.mass_kg*0.125f64.powi(2);
        assert!((mass-expected).abs()<1e-17);
        assert!((bias-spec.mass_kg*9.81*0.125*0.3f64.sin()).abs()<1e-16);
        let mut full=spec.clone();
        full.com_m=[0.01,-0.02,0.03];full.axis=[1.,0.,0.];
        full.tensor_kg_m2=[[0.004,0.0002,-0.0001],[0.0002,0.005,0.0003],[-0.0001,0.0003,0.006]];
        full.armature_kg_m2=0.028;
        let joint=RevoluteJoint::new(full.clone(),0.,0.).unwrap();
        let (mass,bias)=joint.inertia_and_bias();
        assert!((mass-(0.004+0.125*(0.02f64.powi(2)+0.03f64.powi(2))+0.028)).abs()<1e-16);
        assert!((bias-0.125*9.81*(-0.02)).abs()<1e-16);
        for mutate in 0..8 {
            let mut bad=spec.clone();
            match mutate {
                0=>bad.mass_kg=0.,1=>bad.axis=[0.,0.,0.],2=>bad.com_m[0]=f64::NAN,
                3=>bad.tensor_kg_m2[0][1]=0.1,4=>bad.tensor_kg_m2[1][1]=-1.,
                5=>bad.armature_kg_m2=-1.,6=>bad.damping_nm_s_per_rad=f64::INFINITY,
                _=>bad.tensor_kg_m2[0][0]=1.,
            }
            assert!(RevoluteJoint::new(bad,0.,0.).is_err());
        }
        assert!(RevoluteJoint::new(spec.clone(),f64::NAN,0.).is_err());
        assert!(RevoluteJoint::new(spec,0.,f64::INFINITY).is_err());
    }
    #[test]
    #[ignore="ONE frozen case4-only paired rerun; actual engine API"]
    fn reference_hinge_frozen_case4() {
        use std::io::Write;
        let spec:serde_json::Value=serde_json::from_slice(&std::fs::read(std::env::var("HINGE_SPEC").unwrap()).unwrap()).unwrap();
        let c=&spec["cases"][3];assert_eq!(c["id"],4);assert_eq!(c["steps"],200);
        assert_eq!(spec["dt_s"].as_f64().unwrap(),0.002);
        let h=&spec["hinge"];
        let setup=RevoluteSpec{mass_kg:h["mass_kg"].as_f64().unwrap(),
            com_m:std::array::from_fn(|i|h["com_m"][i].as_f64().unwrap()),
            tensor_kg_m2:std::array::from_fn(|r|std::array::from_fn(|col|h["tensor_kg_m2"][r][col].as_f64().unwrap())),
            axis:std::array::from_fn(|i|h["axis"][i].as_f64().unwrap()),armature_kg_m2:0.,damping_nm_s_per_rad:0.,frictionloss_nm:0.};
        let mut joint=RevoluteJoint::new(setup,c["q0_rad"].as_f64().unwrap(),0.).unwrap();
        let mut f=std::fs::OpenOptions::new().create_new(true).write(true).open(std::env::var("HINGE_OUTPUT").unwrap()).unwrap();
        for k in 0..=200 {
            let (q,dq)=joint.state();
            serde_json::to_writer(&mut f,&serde_json::json!({"case":4,"step":k,"q":[q],"dq":[dq]})).unwrap();
            f.write_all(b"\n").unwrap();f.flush().unwrap();
            if k<200 {joint.step(0.,0.002).unwrap();}
        }
    }
}
