//! Exact ORIGINAL-law force-mode elimination using audited rigid-point geometry.
//! No velocity normalization, iterative search, target/tick/root seed or forced
//! spin magnitude. Both roles/signs are checked; original maps remain decisive.
use super::*;
type Z=SVector<f64,6>;
type Linear=SMatrix<f64,6,6>;
fn jac_inf(a:&Jacobian)->f64{(0..3).map(|i|(0..6).map(|j|a[(i,j)].abs()).sum::<f64>()).fold(0.,f64::max)}
fn m_inf(a:&M)->f64{(0..3).map(|i|(0..3).map(|j|a[(i,j)].abs()).sum::<f64>()).fold(0.,f64::max)}

pub(super) fn one(c:&Chart<'_>,limit:usize)->(Option<Solution>,usize,serde_json::Value){
    if limit==0{return (None,0,serde_json::json!({"reason":"no remaining budget"}));}
    let mut calls=1; // Original operator construction and rigid-basis audit.
    let weak=&c.rows[c.order[1]];let strong=&c.rows[c.order[2]];let spec=&c.rows[c.order[0]];
    let n=weak.normal;let d=weak.arm-strong.arm;let dn=n.dot(&d);let dt=d-n*dn;
    let identity=weak.jac-strong.jac+cross(d)*weak.angular;
    let error=jac_inf(&identity);
    let bound=64.*f64::EPSILON*(jac_inf(&weak.jac)+jac_inf(&strong.jac)+m_inf(&cross(d))*jac_inf(&weak.angular));
    let geometry_bound=64.*f64::EPSILON*d.norm();
    let applicable=(n.norm_squared()-1.).abs()<=64.*f64::EPSILON && d.norm()>0.
        && dt.norm()>geometry_bound && dn.abs()>geometry_bound && error<=bound;
    if !applicable{return (None,calls,serde_json::json!({"geometry_applicable":false,
        "rigid_identity_error":error,"rigid_identity_bound":bound,"normal_offset_mm":dn,
        "projected_line_mm":dt.norm(),"geometry_roundoff_bound_mm":geometry_bound}));}
    let e=dt/dt.norm();let side=e.cross(&n).try_normalize(0.).unwrap();
    let current=c.constant+c.k*c.old;let current_spin=V::new(current[7],current[8],current[9]);
    let signs=if current_spin.dot(&e)>0.{[1.,-1.]}else{[-1.,1.]};
    let angular=c.body.inverse_inertia+weak.angular*weak.spin_response.transpose();
    let scale=Z::new(spec.normal.dot(&(spec.k*spec.normal)).sqrt(),
        n.dot(&(weak.k*n)).sqrt(),strong.k[(0,0)].sqrt(),strong.k[(1,1)].sqrt(),strong.k[(2,2)].sqrt(),
        n.dot(&(angular*n)).sqrt());
    if !scale.iter().all(|v|v.is_finite()&&*v>0.){return (None,calls,serde_json::json!({"geometry_applicable":true,"reason":"invalid ORIGINAL response units"}));}
    let mut constraints=SMatrix::<f64,6,10>::zeros();constraints[(0,0)]=1.;
    for i in 0..3 {constraints[(1,1+i)]=n[i];constraints[(2+i,4+i)]=1.;constraints[(5,7+i)]=n[i];}
    let mut rhs=-(constraints*c.constant);rhs[0]-=spec.approach_speed;
    let mut accepted=None;let mut candidates=Vec::new();
    let (mut assemblies,mut factorizations,mut validations)=(0usize,0usize,0usize);
    for sign in signs {
        if calls+3>limit{break;}
        calls+=1;assemblies+=1; // Candidate mode-response/equilibration assembly.
        let roll=e*sign;let slip=side*(sign*dn).signum();
        let mut basis=SMatrix::<f64,10,6>::zeros();basis[(0,0)]=1.;
        for i in 0..3 {
            basis[(1+i,1)]=n[i]-slip[i];basis[(4+i,2+i)]=1.;
            basis[(7+i,1)]=-0.5*roll[i];basis[(7+i,5)]=n[i];
            for j in 0..3 {basis[(7+i,2+j)]=-0.5*roll[i]*n[j];}
        }
        // Composition with ORIGINAL response, never replace/rewrite H/B/J/k.
        let matrix=constraints*c.k*basis;let mut row_scale=Z::zeros();
        let mut valid_scale=true;
        for i in 0..6 {
            let norm=(0..6).map(|j|(matrix[(i,j)]/scale[j]).powi(2)).sum::<f64>().sqrt();
            if norm==0. || !norm.is_finite(){valid_scale=false;break;}row_scale[i]=1./norm;
        }
        if !valid_scale {candidates.push(serde_json::json!({"sign":sign,"accepted":false,"reason":"singular mode equation scale"}));continue;}
        let normalized=Linear::from_fn(|i,j|row_scale[i]*matrix[(i,j)]/scale[j]);
        let b=rhs.component_mul(&row_scale);calls+=1;factorizations+=1; // ONE full-pivot6x6 solve.
        let Some(y)=normalized.full_piv_lu().solve(&b) else{
            candidates.push(serde_json::json!({"sign":sign,"accepted":false,"reason":"singular mode equations; not regularized"}));continue;};
        let z=y.component_div(&scale);let x=basis*z;
        if !x.iter().all(|v|v.is_finite()) {candidates.push(serde_json::json!({"sign":sign,"accepted":false,"reason":"nonfinite mode solve"}));continue;}
        let velocity=c.constant+c.k*x;
        let spin=V::new(velocity[7],velocity[8],velocity[9]);let weak_v=V::new(velocity[1],velocity[2],velocity[3]);
        let roll_speed=spin.dot(&roll);let slip_speed=(c.plane*weak_v).dot(&slip);
        calls+=1;validations+=1; // ORIGINAL full map/cones and actual mode-sign validation.
        if let Some((solution,residual,excess,valid))=c.proposal(x){
            let admitted=valid&&roll_speed>0.&&slip_speed>0.;
            candidates.push(serde_json::json!({"sign":sign,"accepted":admitted,
                "original_map_norm":residual,"original_cone_excess":excess,
                "computed_rolling_speed_rad_s":roll_speed,"computed_weak_slip_speed_mm_s":slip_speed,
                "linear_original_equation_error":(matrix*z-rhs).amax(),
                "speculative_load":z[0],"weak_load_coordinate":z[1]}));
            if admitted&&accepted.is_none(){accepted=Some(solution);}
        }else{candidates.push(serde_json::json!({"sign":sign,"accepted":false,"reason":"undefined total normal load in candidate; no repair"}));}
    }
    let trace=serde_json::json!({"method":"audited_geometry_linear_modes","geometry_applicable":true,
        "mode_order_speculative_sliding_sticking":c.order,"rigid_identity_error":error,"rigid_identity_bound":bound,
        "normal_offset_mm":dn,"projected_line_mm":dt.norm(),"calls":calls,"ceiling":limit,
        "work_counts":{"role_setup_audit":1,"mode_assemblies":assemblies,
            "full_pivot_lu":factorizations,"original_map_cone_sign_checks":validations},
        "all_rolling_signs_considered":candidates.len()==2,"candidates":candidates,
        "accepted_original_map":accepted.is_some()});
    (accepted,calls,trace)
}
