//! Test-only ORIGINAL torsion-stick/active finite geometry laws; no World policy.
use super::*;
type Z=SVector<f64,6>;
type Linear=SMatrix<f64,6,6>;
fn jac_inf(a:&Jacobian)->f64{(0..3).map(|i|(0..6).map(|j|a[(i,j)].abs()).sum::<f64>()).fold(0.,f64::max)}
fn m_inf(a:&M)->f64{(0..3).map(|i|(0..3).map(|j|a[(i,j)].abs()).sum::<f64>()).fold(0.,f64::max)}
#[derive(Clone,Copy)]
struct Mode{roll:f64,twist:Option<f64>,slide:f64}

pub(super) fn one(c:&Chart<'_>,limit:usize)->(Option<Solution>,usize,serde_json::Value){
    if limit==0{return (None,0,serde_json::json!({"calls":0,"reason":"no remaining budget"}));}
    let mut calls=1;
    let weak=&c.rows[c.order[1]];let strong=&c.rows[c.order[2]];let spec=&c.rows[c.order[0]];
    let n=weak.normal;let d=weak.arm-strong.arm;let dn=n.dot(&d);let dt=d-n*dn;
    let error=jac_inf(&(weak.jac-strong.jac+cross(d)*weak.angular));
    let bound=64.*f64::EPSILON*(jac_inf(&weak.jac)+jac_inf(&strong.jac)+m_inf(&cross(d))*jac_inf(&weak.angular));
    let geometry_bound=64.*f64::EPSILON*d.norm();
    let applicable=(n.norm_squared()-1.).abs()<=64.*f64::EPSILON&&d.norm()>0.
        &&dt.norm()>geometry_bound&&dn.abs()>geometry_bound&&error<=bound;
    if !applicable{return (None,calls,serde_json::json!({"calls":calls,"geometry_applicable":false,
        "rigid_identity_error":error,"rigid_identity_bound":bound,"normal_offset_mm":dn,
        "projected_line_mm":dt.norm(),"geometry_roundoff_bound_mm":geometry_bound}));}
    let e=dt/dt.norm();let side=e.cross(&n).try_normalize(0.).unwrap();
    let current=c.constant+c.k*c.old;let spin=V::new(current[7],current[8],current[9]);
    let weak_v=V::new(current[1],current[2],current[3]);
    let ranked=|x:f64|if x>0.{[1.,-1.]}else{[-1.,1.]};
    let roll_signs=ranked(spin.dot(&e));let twist_signs=ranked(spin.dot(&n));let slide_signs=ranked(weak_v.dot(&side));
    let mut modes=Vec::new();
    for q in roll_signs{modes.push(Mode{roll:q,twist:None,slide:(q*dn).signum()});}
    for q in roll_signs{for t in twist_signs{for s in slide_signs{modes.push(Mode{roll:q,twist:Some(t),slide:s});}}}
    let angular=c.body.inverse_inertia+weak.angular*weak.spin_response.transpose();
    let scale=Z::new(spec.normal.dot(&(spec.k*spec.normal)).sqrt(),n.dot(&(weak.k*n)).sqrt(),
        strong.k[(0,0)].sqrt(),strong.k[(1,1)].sqrt(),strong.k[(2,2)].sqrt(),n.dot(&(angular*n)).sqrt());
    if !scale.iter().all(|v|v.is_finite()&&*v>0.){return (None,calls,serde_json::json!({"calls":calls,
        "geometry_applicable":true,"reason":"invalid ORIGINAL response units"}));}
    let mut accepted=None;let mut candidates=Vec::new();
    let (mut assemblies,mut factorizations,mut validations)=(0usize,0usize,0usize);
    for mode in modes {
        if calls+3>limit{break;}
        calls+=1;assemblies+=1;
        let dim=if mode.twist.is_some(){5}else{6};
        let roll=e*mode.roll;let slip=side*mode.slide;
        let direction=-0.5*roll-mode.twist.unwrap_or(0.)*5.*n;
        let mut basis=SMatrix::<f64,10,6>::zeros();basis[(0,0)]=1.;
        for i in 0..3 {
            basis[(1+i,1)]=n[i]-slip[i];basis[(4+i,2+i)]=1.;basis[(7+i,1)]=direction[i];
            for j in 0..3{basis[(7+i,2+j)]=direction[i]*n[j];}
            if dim==6{basis[(7+i,5)]=n[i];}
        }
        let mut constraints=SMatrix::<f64,6,10>::zeros();constraints[(0,0)]=1.;
        for i in 0..3{constraints[(1,1+i)]=n[i];constraints[(2+i,4+i)]=1.;if dim==6{constraints[(5,7+i)]=n[i];}}
        let matrix=constraints*c.k*basis;let mut rhs=-(constraints*c.constant);rhs[0]-=spec.approach_speed;
        let mut row_scale=Z::zeros();let mut valid_scale=true;
        for i in 0..dim {
            let norm=(0..dim).map(|j|(matrix[(i,j)]/scale[j]).powi(2)).sum::<f64>().sqrt();
            if norm==0.||!norm.is_finite(){valid_scale=false;break;}row_scale[i]=1./norm;
        }
        let family=if dim==6{"torsion_stick"}else{"torsion_active"};
        let mut trace=serde_json::json!({"family":family,"dimension":dim,"roll_sign":mode.roll,
            "twist_sign":mode.twist,"slide_sign":mode.slide,"accepted":false});
        if !valid_scale{trace["reason"]=serde_json::json!("singular mode equation scale");candidates.push(trace);continue;}
        calls+=1;factorizations+=1;
        let normalized=Linear::from_fn(|i,j|row_scale[i]*matrix[(i,j)]/scale[j]);let b=rhs.component_mul(&row_scale);
        let solved=if dim==6{normalized.full_piv_lu().solve(&b)}else{
            let m=SMatrix::<f64,5,5>::from_fn(|i,j|normalized[(i,j)]);
            let b=SVector::<f64,5>::from_fn(|i,_|b[i]);
            m.full_piv_lu().solve(&b).map(|v|Z::from_fn(|i,_|if i<5{v[i]}else{0.}))
        };
        let Some(y)=solved else{trace["reason"]=serde_json::json!("singular ORIGINAL equations; no regularization");candidates.push(trace);continue;};
        let z=y.component_div(&scale);let x=basis*z;
        if !x.iter().all(|v|v.is_finite()){trace["reason"]=serde_json::json!("nonfinite mode solve");candidates.push(trace);continue;}
        let velocity=c.constant+c.k*x;let omega=V::new(velocity[7],velocity[8],velocity[9]);
        let weak_velocity=V::new(velocity[1],velocity[2],velocity[3]);
        let rolling_speed=omega.dot(&roll);let slide_speed=(c.plane*weak_velocity).dot(&slip);
        let twist_speed=mode.twist.map(|q|q*omega.dot(&n));
        calls+=1;validations+=1;
        if let Some((solution,residual,excess,valid))=c.proposal(x){
            let admitted=valid&&rolling_speed>0.&&slide_speed>0.&&twist_speed.is_none_or(|v|v>0.);
            trace["accepted"]=serde_json::json!(admitted);trace["original_map_norm"]=serde_json::json!(residual);
            trace["original_cone_excess"]=serde_json::json!(excess);
            trace["computed_rolling_speed_rad_s"]=serde_json::json!(rolling_speed);
            trace["computed_weak_slip_speed_mm_s"]=serde_json::json!(slide_speed);
            trace["computed_twist_speed_rad_s"]=serde_json::json!(twist_speed);
            trace["linear_original_equation_error"]=serde_json::json!((matrix*z-rhs).amax());
            if admitted&&accepted.is_none(){accepted=Some(solution);}
        }else{trace["reason"]=serde_json::json!("undefined total normal load; no repair");}
        candidates.push(trace);
    }
    let trace=serde_json::json!({"method":"audited_geometry_torsion_stick_and_active","calls":calls,
        "geometry_applicable":true,"mode_order_speculative_sliding_sticking":c.order,
        "rigid_identity_error":error,"rigid_identity_bound":bound,"normal_offset_mm":dn,
        "projected_line_mm":dt.norm(),"all_ten_finite_modes_considered":candidates.len()==10,
        "work_counts":{"role_setup_audit":1,"mode_assemblies":assemblies,"full_pivot_lu":factorizations,
            "original_map_cone_sign_checks":validations},"candidates":candidates,
        "accepted_original_map":accepted.is_some()});
    (accepted,calls,trace)
}
