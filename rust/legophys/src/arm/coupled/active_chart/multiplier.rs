//! Exact dual-multiplier chart; avoids dividing by tiny/reversing slip velocity.
//! Beta/gamma are mathematical sliding multipliers, NOT physical damping/forces.
use super::*;
type Z=SVector<f64,12>;
type J=SMatrix<f64,12,12>;

fn initialize(c:&Chart<'_>)->Option<(Z,Z)> {
    let x=c.old;let v=c.constant+c.k*x;
    let p=c.plane*V::new(x[1],x[2],x[3]);let torque=c.plane*V::new(x[7],x[8],x[9]);
    let slip=c.plane*V::new(v[1],v[2],v[3]);let roll=c.plane*V::new(v[7],v[8],v[9]);
    if p.norm_squared()==0. || torque.norm_squared()==0. {return None;}
    let mut z=Z::zeros();let mut scale=Z::zeros();
    for i in 0..10 {z[i]=x[i];scale[i]=c.scale[i];}
    z[10]=(-slip.dot(&p)/p.norm_squared()).max(0.);
    z[11]=(-roll.dot(&torque)/torque.norm_squared()).max(0.);
    scale[10]=p.norm();scale[11]=torque.norm();
    (z.iter().chain(scale.iter()).all(|v|v.is_finite())).then_some((z,scale))
}

fn equations(c:&Chart<'_>,z:Z)->Option<(Z,J)> {
    let x=X::from_column_slice(&z.as_slice()[..10]);let v=c.constant+c.k*x;
    let weak_v=V::new(v[1],v[2],v[3]);let strong_v=V::new(v[4],v[5],v[6]);let spin=V::new(v[7],v[8],v[9]);
    let weak_p=V::new(x[1],x[2],x[3]);let strong_p=V::new(x[4],x[5],x[6]);let torque=V::new(x[7],x[8],x[9]);
    let p=c.plane*weak_p;let t=c.plane*torque;let plen=p.norm();let tlen=t.norm();
    if plen==0. || tlen==0. {return None;}
    let load=c.n.dot(&weak_p);let total=c.n.dot(&(weak_p+strong_p));
    let beta=z[10];let gamma=z[11];let mut f=Z::zeros();let mut j=J::zeros();
    f[0]=v[0]+c.rows[c.order[0]].approach_speed;f[1]=c.n.dot(&weak_v);
    for i in 0..3 {f[2+i]=strong_v[i];}
    for i in 0..2 {f[5+i]=c.tangent[i].dot(&(c.plane*weak_v+p*beta));f[9+i]=c.tangent[i].dot(&(c.plane*spin+t*gamma));}
    f[7]=plen-load;f[8]=c.n.dot(&spin);f[11]=tlen-0.5*total;
    for col in 0..12 {
        let dv=if col<10{V::new(c.k[(1,col)],c.k[(2,col)],c.k[(3,col)])}else{V::zeros()};
        let dw=if col<10{V::new(c.k[(7,col)],c.k[(8,col)],c.k[(9,col)])}else{V::zeros()};
        let dp=V::from_fn(|i,_|if col==1+i{1.}else{0.});
        let dt=V::from_fn(|i,_|if col==7+i{1.}else{0.});
        let dl=c.n.dot(&dp);let dtotal=dl+if (4..7).contains(&col){c.n[col-4]}else{0.};
        j[(0,col)]=if col<10{c.k[(0,col)]}else{0.};j[(1,col)]=c.n.dot(&dv);j[(8,col)]=c.n.dot(&dw);
        for i in 0..3 {j[(2+i,col)]=if col<10{c.k[(4+i,col)]}else{0.};}
        let dc=c.plane*dv+c.plane*dp*beta+if col==10{p}else{V::zeros()};
        let dr=c.plane*dw+c.plane*dt*gamma+if col==11{t}else{V::zeros()};
        for i in 0..2 {j[(5+i,col)]=c.tangent[i].dot(&dc);j[(9+i,col)]=c.tangent[i].dot(&dr);}
        j[(7,col)]=(p/plen).dot(&(c.plane*dp))-dl;
        j[(11,col)]=(t/tlen).dot(&(c.plane*dt))-0.5*dtotal;
    }
    f.iter().chain(j.iter()).all(|v|v.is_finite()).then_some((f,j))
}

pub(super) fn derivative_error(c:&Chart<'_>)->Option<f64> {
    let (z,_)=initialize(c)?;let (_,exact)=equations(c,z)?;let mut numeric=J::zeros();
    for col in 0..12 {
        let h=if col<10{(z[col].abs()*1e-7).max(1e-3)}else{1e-7};
        let mut delta=Z::zeros();delta[col]=h;
        let plus=equations(c,z+delta)?.0;let minus=equations(c,z-delta)?.0;
        numeric.set_column(col,&((plus-minus)/(2.*h)));
    }
    Some((exact-numeric).norm()/numeric.norm().max(1.))
}

pub(super) fn one(c:&Chart<'_>,limit:usize)->(Option<Solution>,usize,serde_json::Value) {
    if limit<2{return (None,0,serde_json::json!({"reason":"insufficient charged budget"}));}
    let Some((old,scale))=initialize(c) else{return (None,0,serde_json::json!({"reason":"undefined current impulse direction","method":"dual_multiplier"}));};
    let Some((mut f,mut j))=equations(c,old) else{return (None,0,serde_json::json!({"reason":"invalid multiplier chart","method":"dual_multiplier"}));};
    let mut calls=1;let mut row_scale=Z::zeros();
    for i in 0..12 {
        let norm=(0..12).map(|k|(j[(i,k)]/scale[k]).powi(2)).sum::<f64>().sqrt();
        if norm==0. || !norm.is_finite(){return (None,calls,serde_json::json!({"reason":"singular multiplier scale","method":"dual_multiplier_original_merit"}));}
        row_scale[i]=1./norm;
    }
    let mut y=old.component_mul(&scale);let mut accepted=None;
    calls+=1;
    let Some((_,mut last_residual,mut last_excess,_))=c.proposal(X::from_column_slice(&old.as_slice()[..10])) else {
        return (None,calls,serde_json::json!({"reason":"undefined current law merit"}));
    };
    // Globalize against the ORIGINAL row law/cones, never a merely small
    // chart residual at a mathematically anti-dissipative solution.
    let mut merit=last_residual.powi(2)+last_excess.max(0.).powi(2);
    let mut last_beta=old[10];let mut last_gamma=old[11];
    'outer: while calls<limit {
        let scaled=f.component_mul(&row_scale);
        let matrix=J::from_fn(|i,k|row_scale[i]*j[(i,k)]/scale[k]);
        let Some(direction)=matrix.full_piv_lu().solve(&(-scaled)) else{break;};
        if !direction.iter().all(|v|v.is_finite()){break;}
        let mut fraction=1.;
        while calls<limit {
            let mut trial=y+direction*fraction;
            // ORIGINAL nonnegative dual domain. This is projection of
            // numerical trial coordinates, not physical damping/forces.
            trial[10]=trial[10].max(0.);trial[11]=trial[11].max(0.);
            if trial==y{break 'outer;}calls+=1;
            if let Some((next_f,next_j))=equations(c,trial.component_div(&scale)) {
                if calls>=limit{break 'outer;}calls+=1;
                let z=trial.component_div(&scale);let x=X::from_column_slice(&z.as_slice()[..10]);
                if let Some((solution,residual,excess,valid))=c.proposal(x){
                    let next_merit=residual.powi(2)+excess.max(0.).powi(2);
                    if next_merit<merit {
                        y=trial;f=next_f;j=next_j;merit=next_merit;
                        last_residual=residual;last_excess=excess;last_beta=z[10];last_gamma=z[11];
                        if valid && last_beta>0. && last_gamma>0.{accepted=Some(solution);break 'outer;}
                        continue 'outer;
                    }
                }
            }
            fraction*=0.5;if fraction==0.{break 'outer;}
        }
    }
    let trace=serde_json::json!({"method":"dual_multiplier_original_merit","mode_order_speculative_sliding_sticking":c.order,
        "calls":calls,"ceiling":limit,"accepted_original_map":accepted.is_some(),
        "last_original_map_norm":last_residual.is_finite().then_some(last_residual),
        "last_cone_excess":last_excess.is_finite().then_some(last_excess),
        "sliding_multiplier":last_beta.is_finite().then_some(last_beta),"rolling_multiplier":last_gamma.is_finite().then_some(last_gamma)});
    (accepted,calls,trace)
}
