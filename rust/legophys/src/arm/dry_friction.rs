//! Load-independent joint friction; exact law frozen before code at c60d63e.
//! No contact/limit constraints are solved here. No hardware-force certificate.
use super::dynamics::velocity_kick;
use rapier3d::na::{SMatrix, SVector};

thread_local! {
    /// Stick/slide face of the last kick: a guess only, always checked.
    static LAST_FACE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

pub(super) struct FrictionStep<const N:usize> {
    pub free_velocity: SVector<f64,N>,
    pub impulse: SVector<f64,N>,
    pub kkt_velocity_error: f64,
    pub faces: usize,
    /// Friction-only kinetic-energy change, joules (roundoff-scaled KKT).
    pub energy_change: f64,
}

/// Coupled maximum-dissipation impulse. All-zero F calls the original kick
/// WITHOUT inserting new dynamics arithmetic into that path.
pub(super) fn kick<const N:usize>(dq:&mut SVector<f64,N>, inv:SMatrix<f64,N,N>,
    motor:SVector<f64,N>, bias:SVector<f64,N>, dt:f64, friction:[f64;N])
    -> Result<FrictionStep<N>,String> {
    #[cfg(test)] let before=*dq;
    let result=solve_kick(dq,inv,motor,bias,dt,friction);
    #[cfg(test)] if let Ok(ref step)=result {record(&before,dq,&inv,&motor,&bias,dt,&friction,step);}
    result
}
macro_rules! face_solve {
    ($k:literal, $interior:expr, $state:expr, $inv:expr, $free:expr, $p:expr) => {{
        let (interior, state, inv, free, p) = ($interior, $state, $inv, $free, $p);
        let block=SMatrix::<f64,$k,$k>::from_fn(|r,c|inv[(interior[r],interior[c])]);
        let rhs=SVector::<f64,$k>::from_fn(|r,_| {
            let i=interior[r];
            -free[i]-(0..N).filter(|j|state[*j]!=0).map(|j|inv[(i,j)]*p[j]).sum::<f64>()
        });
        match block.lu().solve(&rhs) {
            Some(solution)=>{for (r,&i) in interior.iter().enumerate() {p[i]=solution[r];} true}
            None=>false,
        }
    }};
}
fn solve_kick<const N:usize>(dq:&mut SVector<f64,N>, inv:SMatrix<f64,N,N>,
    motor:SVector<f64,N>, bias:SVector<f64,N>, dt:f64, friction:[f64;N])
    -> Result<FrictionStep<N>,String> {
    if friction.iter().all(|f|*f==0.) {
        velocity_kick(dq,inv,motor,bias,dt);
        return Ok(FrictionStep{free_velocity:*dq,impulse:SVector::zeros(),
            kkt_velocity_error:0.,faces:0,energy_change:0.});
    }
    if N==0 || N>6 || !dt.is_finite() || dt<=0.
        || friction.iter().any(|f|!f.is_finite() || *f<0.)
        || !dq.iter().chain(inv.iter()).chain(motor.iter()).chain(bias.iter()).all(|v|v.is_finite()) {
        return Err("invalid dry-friction dimensions/inputs".into());
    }
    let norm=inv.row_iter().map(|row|row.iter().map(|x|x.abs()).sum::<f64>()).fold(0.,f64::max);
    if (inv-inv.transpose()).amax()>512.*f64::EPSILON*norm
        || inv.cholesky().is_none() {
        return Err("dry-friction inverse mass is not symmetric positive definite".into());
    }
    let limits=SVector::<f64,N>::from_fn(|i,_|dt*friction[i]);
    if !limits.iter().all(|x|x.is_finite()) {return Err("dry-friction impulse bound overflow".into());}
    let mut free=*dq;
    velocity_kick(&mut free,inv,motor,bias,dt);
    if !free.iter().all(|x|x.is_finite()) {return Err("nonfinite free joint velocity".into());}
    let faces=3usize.pow(N as u32);
    let mut best:Option<(f64,SVector<f64,N>,SVector<f64,N>,f64)>=None;
    // The problem is strictly convex, so a face that passes the KKT test IS the solution. With LEGOPHYS_ARM_REUSE
    // the face of the previous kick is tried first; the enumeration only runs when the joints change stick/slide state.
    let guess=crate::env_flag!("LEGOPHYS_ARM_REUSE").then(||LAST_FACE.with(|f|f.get())).filter(|&f|f<faces);
    for (attempt,code) in guess.into_iter().chain(0..faces).enumerate() {
        if attempt==1 && guess.is_some() && best.is_some() {break;}
        let mut digits=code;
        let mut state=[0u8;N];
        let mut p=SVector::<f64,N>::zeros();
        let mut ibuf=[0usize;6];
        let mut ilen=0usize;
        let mut duplicate=false;
        for i in 0..N {
            state[i]=(digits%3) as u8;digits/=3;
            if limits[i]==0. { if state[i]!=0 {duplicate=true;} continue; }
            match state[i] {0=>{ibuf[ilen]=i;ilen+=1;},1=>p[i]=-limits[i],_=>p[i]=limits[i]}
        }
        let interior=&ibuf[..ilen];
        if duplicate {continue;}
        if !interior.is_empty() {
            // Stack-allocated (const-size) copy of the same nalgebra LU as the
            // former DMatrix path: generic over the dimension, so identical
            // arithmetic, without 3^N heap allocations per step.
            let ok=match interior.len() {
                1=>face_solve!(1,interior,&state,&inv,&free,&mut p),
                2=>face_solve!(2,interior,&state,&inv,&free,&mut p),
                3=>face_solve!(3,interior,&state,&inv,&free,&mut p),
                4=>face_solve!(4,interior,&state,&inv,&free,&mut p),
                5=>face_solve!(5,interior,&state,&inv,&free,&mut p),
                6=>face_solve!(6,interior,&state,&inv,&free,&mut p),
                _=>unreachable!(),
            };
            if !ok {continue;}
        }
        if interior.iter().any(|&i|p[i]<=-limits[i] || p[i]>=limits[i]) {continue;}
        // No feasibility clipping; a boundary face assigns its bound exactly.
        if p.iter().enumerate().any(|(i,x)|!x.is_finite() || *x < -limits[i] || *x > limits[i]) {continue;}
        let response=inv*p;
        let velocity=free+response;
        let tolerance=512.*f64::EPSILON*(free.amax()+norm*p.amax()).max(1e-12);
        let mut error=0f64;
        for i in 0..N {
            if limits[i]==0. {continue;}
            error=error.max(match state[i] {0=>velocity[i].abs(),1=>(-velocity[i]).max(0.),_=>velocity[i].max(0.)});
        }
        if !error.is_finite() || error>tolerance {continue;}
        let objective=0.5*p.dot(&response)+free.dot(&p);
        if !objective.is_finite() {continue;}
        if best.as_ref().is_none_or(|(old,_,_,_)|objective<*old) {
            best=Some((objective,p,velocity,error));
            LAST_FACE.with(|f|f.set(code));
        }
    }
    let Some((energy_change,impulse,velocity,kkt_velocity_error))=best else {
        return Err("no KKT-valid dry-friction face; no fallback/tolerance increase".into());
    };
    *dq=velocity;
    Ok(FrictionStep{free_velocity:free,impulse,kkt_velocity_error,faces,energy_change})
}

#[cfg(test)]
thread_local! {
    static RECORD:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static LAST:std::cell::RefCell<Option<serde_json::Value>>=const{std::cell::RefCell::new(None)};
}
#[cfg(test)]
pub(crate) fn observe(enabled:bool) {
    RECORD.with(|s|s.set(enabled));LAST.with(|s|assert!(s.borrow().is_none(),"unconsumed friction record"));
}
#[cfg(test)]
pub(crate) fn take_observation()->serde_json::Value {
    LAST.with(|s|s.borrow_mut().take().expect("actual shared dry-friction kick not observed"))
}
#[cfg(test)]
fn record<const N:usize>(before:&SVector<f64,N>,after:&SVector<f64,N>,inv:&SMatrix<f64,N,N>,
    motor:&SVector<f64,N>,bias:&SVector<f64,N>,dt:f64,friction:&[f64;N],step:&FrictionStep<N>) {
    if !RECORD.with(|s|s.get()) {return;}
    let value=serde_json::json!({"pre_dq":before.as_slice(),"post_kick_dq":after.as_slice(),
        "inverse_mass":(0..N).map(|r|(0..N).map(|c|inv[(r,c)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "actual_motor_Nm":motor.as_slice(),"bias_Nm":bias.as_slice(),"dt_s":dt,
        "frictionloss_Nm":friction.as_slice(),"free_dq":step.free_velocity.as_slice(),
        "friction_impulse_Nm_s":step.impulse.as_slice(),"kkt_velocity_error_rad_s":step.kkt_velocity_error,
        "faces":step.faces,"friction_energy_change_J":step.energy_change});
    LAST.with(|s|{assert!(s.borrow().is_none(),"friction observer overwrite");*s.borrow_mut()=Some(value);});
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scalar(v:f64,torque:f64,f:f64)->(f64,f64) {
        let mut dq=SVector::<f64,1>::from([v]);
        let d=kick(&mut dq,SMatrix::from_element(1.),SVector::from([torque]),SVector::zeros(),1.,[f]).unwrap();
        assert!(d.energy_change<=1e-14 && d.kkt_velocity_error<1e-13);
        (dq[0],d.impulse[0])
    }
    #[test]
    fn pure_stick_slip_threshold_sign_and_no_reverse() {
        for sign in [-1.,1.] {
            let (v,p)=scalar(0.,sign*0.04,0.052);
            assert_eq!(v,0.);assert_eq!(p,-sign*0.04);
            let (v,p)=scalar(0.,sign*0.052,0.052);
            assert_eq!(v,0.);assert_eq!(p,-sign*0.052);
            let (v,p)=scalar(0.,sign*0.06,0.052);
            assert!((v-sign*0.008).abs()<1e-17);assert_eq!(p,-sign*0.052);
            let (v,p)=scalar(sign*0.1,0.,0.052);
            assert!((v-sign*0.048).abs()<1e-17);assert_eq!(p,-sign*0.052);
            let (v,p)=scalar(sign*0.01,0.,0.052);
            assert_eq!(v,0.);assert_eq!(p,-sign*0.01);
        }
    }
    #[test]
    fn pure_full_mass_coupling_and_zero_friction_passthrough() {
        // M=[[2,1],[1,2]], free velocity[.1,0]. Holding BOTH requires p[-.2,-.1].
        // A per-joint sign(v) force misses the second impulse entirely.
        let inv=SMatrix::<f64,2,2>::new(2./3.,-1./3.,-1./3.,2./3.);
        let mut dq=SVector::<f64,2>::from([0.1,0.]);
        let d=kick(&mut dq,inv,SVector::zeros(),SVector::zeros(),1.,[1.,1.]).unwrap();
        assert!(dq.amax()<1e-16 && (d.impulse[0]+0.2).abs()<1e-16 && (d.impulse[1]+0.1).abs()<1e-16);
        let mut dq=SVector::<f64,2>::from([0.1,0.]);
        let d=kick(&mut dq,inv,SVector::zeros(),SVector::zeros(),1.,[0.01,0.]).unwrap();
        assert_eq!(d.impulse[1],0.);assert!(dq[1]>0. && dq[0]>0.);
        let motor=SVector::from([0.01,-0.02]);let bias=SVector::from([0.3,0.4]);
        let mut old=SVector::from([0.1,-0.2]);let mut new=old;
        velocity_kick(&mut old,inv,motor,bias,0.002);
        let d=kick(&mut new,inv,motor,bias,0.002,[0.,-0.]).unwrap();
        for i in 0..2 {assert_eq!(old[i].to_bits(),new[i].to_bits());}
        assert_eq!(d.faces,0);
    }
    #[test]
    fn pure_rejects_bad_inputs_without_state_mutation() {
        for f in [-1.,f64::NAN,f64::INFINITY] {
            let mut dq=SVector::<f64,1>::from([0.1]);
            assert!(kick(&mut dq,SMatrix::from_element(1.),SVector::zeros(),SVector::zeros(),0.002,[f]).is_err());
            assert_eq!(dq[0],0.1);
        }
        for dt in [0.,-1.,f64::INFINITY] {
            let mut dq=SVector::<f64,1>::zeros();
            assert!(kick(&mut dq,SMatrix::from_element(1.),SVector::zeros(),SVector::zeros(),dt,[0.052]).is_err());
        }
    }
}
