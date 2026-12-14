//! TEST-ONLY exact mixed-law charts. No target/tick/root seed or outcome selector.
//! Finite two role assignments ranked solely by current Coulomb utilization.
//! Trial impulses never touch a World. Original map/cones decide acceptance.
use super::*;
use rapier3d::na::{SMatrix,SVector};
type X=SVector<f64,10>;
type K=SMatrix<f64,10,10>;
type U=SVector<f64,12>;
type H=SMatrix<f64,6,12>;
type B=SMatrix<f64,12,6>;
type Response=SMatrix<f64,12,10>;
mod multiplier;
mod geometry;
mod geometry_extended;
#[derive(Clone,Copy)]
enum Method {Velocity,Multiplier}

pub(super) struct Solution { pub impulses:Vec<(V,V)>,pub velocity:U,pub residual:f64 }
pub(super) struct Report { pub solution:Option<Solution>,pub no_op:bool,pub calls:usize,pub traces:Vec<serde_json::Value>,pub residual:Option<f64> }

#[derive(Default,Clone,Copy)]
struct Stats {eligible:usize,accepted:usize,no_op:usize,failed:usize,calls:usize,max_calls:usize,post_rejected:usize,max_post_norm:f64}
thread_local! {
    static ENABLED:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static DUAL:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static STATS:std::cell::RefCell<Stats>=std::cell::RefCell::new(Stats::default());
}
pub(super) fn configure(enabled:bool){ENABLED.with(|v|v.set(enabled));DUAL.with(|v|v.set(false));STATS.with(|v|*v.borrow_mut()=Stats::default());}
pub(super) fn configure_multiplier(enabled:bool){DUAL.with(|v|v.set(enabled));}
pub(super) fn enabled()->bool{ENABLED.with(|v|v.get())}
pub(super) fn note(calls:usize,accepted:bool,no_op:bool,post_rejected:bool,post_norm:f64){
    if calls==0{return;}
    STATS.with(|v|{let mut s=v.borrow_mut();s.eligible+=1;s.accepted+=usize::from(accepted);s.no_op+=usize::from(no_op);
        s.failed+=usize::from(!accepted&&!no_op);s.calls+=calls;s.max_calls=s.max_calls.max(calls);
        s.post_rejected+=usize::from(post_rejected);if post_norm.is_finite(){s.max_post_norm=s.max_post_norm.max(post_norm);}});
}
pub(super) fn stats()->serde_json::Value{STATS.with(|v|{let s=*v.borrow();serde_json::json!({"enabled":enabled(),
    "method":DUAL.with(|v|if v.get(){"dual_multiplier"}else{"normalized_velocity"}),
    "eligible":s.eligible,"accepted":s.accepted,"no_op":s.no_op,"failed":s.failed,"charged_calls":s.calls,
    "max_calls":s.max_calls,"post_rejected":s.post_rejected,"max_accepted_post_norm":s.max_post_norm})})}

fn cross(a:V)->M { M::new(0.,-a.z,a.y,a.z,0.,-a.x,-a.y,a.x,0.) }
fn state(body:&Body,dq:Q)->U {
    U::from_iterator(body.velocity.iter().chain(body.spin.iter()).chain(dq.iter()).copied())
}
fn operators(row:&Row,body:&Body)->(H,B) {
    let mut h=H::zeros();let mut b=B::zeros();
    let spin=body.inverse_inertia*cross(row.arm);
    for i in 0..3 { for j in 0..3 {
        h[(i,j)]=if i==j {1.} else {0.};
        h[(i,j+3)]=-cross(row.arm)[(i,j)];
        h[(i+3,j+3)]=if i==j {1.} else {0.};
        b[(i,j)]=if i==j {body.inverse_mass} else {0.};
        b[(i+3,j)]=spin[(i,j)];b[(i+3,j+3)]=body.inverse_inertia[(i,j)];
    }}
    for i in 0..3 { for j in 0..6 {
        h[(i,j+6)]=-row.jac[(i,j)];h[(i+3,j+6)]=-row.angular[(i,j)];
        b[(j+6,i)]=-row.response[(i,j)];b[(j+6,i+3)]=-row.spin_response[(i,j)];
    }}
    (h,b)
}

// The original scalar row map, evaluated WITHOUT applying a trial impulse.
fn validation(rows:&[Row],body:&Body,u:U,p:&[(V,V)])->(f64,f64) {
    let v=V::new(u[0],u[1],u[2]);let w=V::new(u[3],u[4],u[5]);
    let dq=Q::from_column_slice(&u.as_slice()[6..]);
    let mut residual=0f64;let mut excess=0f64;
    for (row,(impulse,torque)) in rows.iter().zip(p) {
        let n=row.normal;let load=n.dot(impulse);
        excess=excess.max(-load).max((*impulse-n*load).norm()-load);
        if row.approach_speed>0. {
            excess=excess.max((*impulse-n*load).norm()).max(torque.norm());
        } else {
            let axial=n.dot(torque);
            excess=excess.max(axial.abs()-5.*load).max((*torque-n*axial).norm()-0.5*load);
        }
        let relative=v+w.cross(&row.arm)-row.jac*dq;
        let kn=n.dot(&(row.k*n));
        let next_load=(load-(n.dot(&relative)+row.approach_speed)/kn).max(0.);
        let trial=*impulse-(relative+row.k*n*(next_load-load))/(row.k.trace()-kn);
        let tangent=trial-n*n.dot(&trial);
        let next=n*next_load+if row.approach_speed>0. {V::zeros()} else {tangent.cap_magnitude(next_load)};
        let dp=next-*impulse;residual=residual.max(dp.norm());
        if row.approach_speed==0. {
            let angular=body.inverse_inertia+row.angular*row.spin_response.transpose();
            let linear=body.inverse_inertia*cross(row.arm)+row.angular*row.response.transpose();
            let spin=w-row.angular*dq+linear*dp;
            let trial=*torque-spin/angular.trace();let axial=n.dot(&trial);
            let next=n*axial.clamp(-5.*next_load,5.*next_load)+(trial-n*axial).cap_magnitude(0.5*next_load);
            residual=residual.max((next-*torque).norm());
        }
    }
    (residual,excess)
}

pub(super) fn affine_free_velocity(rows:&[Row],body:&Body,dq:Q)->Vec<f64>{
    let mut free=state(body,dq);
    for row in rows {
        let (_,b)=operators(row,body);
        let p=SVector::<f64,6>::from_iterator(row.impulse.iter().chain(row.torque.iter()).copied());
        free-=b*p;
    }
    free.iter().copied().collect()
}

// Read-only basin observations. No chart/root solve is called here.
pub(super) fn law_observation(rows:&[Row],body:&Body,dq:Q)->serde_json::Value{
    let p:Vec<_>=rows.iter().map(|r|(r.impulse,r.torque)).collect();
    let (map,cone)=validation(rows,body,state(body,dq),&p);
    let data:Vec<_>=rows.iter().enumerate().map(|(index,r)|{
        let n=r.normal;let load=n.dot(&r.impulse);let tangent=r.impulse-n*load;
        let axial=n.dot(&r.torque);let rolling=r.torque-n*axial;
        let velocity=body.speed(r.arm)-r.jac*dq;let vn=n.dot(&velocity);let vt=velocity-n*vn;
        let spin=body.spin-r.angular*dq;let wn=n.dot(&spin);let wt=spin-n*wn;
        let slack=vn+r.approach_speed;let kn=n.dot(&(r.k*n));
        let next=(load-slack/kn).max(0.);
        let ratio=|amount:f64,bound:f64|if bound>0.{Some(amount/bound)}else{None};
        let alignment=|force:V,speed:V|{let scale=force.norm()*speed.norm();if scale>0.{Some(-force.dot(&speed)/scale)}else{None}};
        serde_json::json!({"index":index,"slot":r.slot,"speculative":r.approach_speed>0.,
            "normal_load":load,"normal_slack_mm_s":slack,"normal_update_defect":(next-load).abs(),
            "coulomb_margin":load-tangent.norm(),"rolling_margin":0.5*load-rolling.norm(),
            "twisting_margin":5.*load-axial.abs(),
            "coulomb_utilization":ratio(tangent.norm(),load),"rolling_utilization":ratio(rolling.norm(),0.5*load),
            "twisting_utilization":ratio(axial.abs(),5.*load),
            "tangential_velocity_mm_s":[vt.x,vt.y,vt.z],"tangential_speed_mm_s":vt.norm(),
            "rolling_velocity_rad_s":[wt.x,wt.y,wt.z],"rolling_speed_rad_s":wt.norm(),"torsion_velocity_rad_s":wn,
            "tangent_dissipation_sign_product":-tangent.dot(&vt),"rolling_dissipation_sign_product":-rolling.dot(&wt),
            "torsion_dissipation_sign_product":-axial*wn,
            "tangent_opposition_cosine":alignment(tangent,vt),"rolling_opposition_cosine":alignment(rolling,wt)})
    }).collect();
    serde_json::json!({"original_map_norm":map,"original_cone_excess":cone,"rows":data,
        "body_velocity_mm_s":[body.velocity.x,body.velocity.y,body.velocity.z],
        "body_spin_rad_s":[body.spin.x,body.spin.y,body.spin.z],"dq":dq.as_slice()})
}

struct Chart<'a> {
    rows:&'a[Row],body:&'a Body,order:[usize;3],free:U,response:Response,
    k:K,constant:X,old:X,scale:X,n:V,tangent:[V;2],plane:M,
}
impl<'a> Chart<'a> {
    fn new(rows:&'a[Row],body:&'a Body,dq:Q,order:[usize;3])->Option<Self> {
        let rr=order.map(|i|&rows[i]);
        let ops=rr.map(|r|operators(r,body));
        let mut free=state(body,dq);
        for (row,(_,b)) in rr.iter().zip(&ops) {
            let p=SVector::<f64,6>::from_iterator(row.impulse.iter().chain(row.torque.iter()).copied());
            free-=b*p;
        }
        let mut h=SMatrix::<f64,10,12>::zeros();let mut response=Response::zeros();
        for j in 0..12 {
            h[(0,j)]=(0..3).map(|i|rr[0].normal[i]*ops[0].0[(i,j)]).sum();
            for i in 0..3 {h[(1+i,j)]=ops[1].0[(i,j)];h[(4+i,j)]=ops[2].0[(i,j)];h[(7+i,j)]=ops[1].0[(i+3,j)];}
        }
        for i in 0..12 {
            response[(i,0)]=(0..3).map(|j|ops[0].1[(i,j)]*rr[0].normal[j]).sum();
            for j in 0..3 {response[(i,1+j)]=ops[1].1[(i,j)];response[(i,4+j)]=ops[2].1[(i,j)];response[(i,7+j)]=ops[1].1[(i,j+3)];}
        }
        let k=h*response;let constant=h*free;let mut scale=X::zeros();
        for i in 0..10 {if k[(i,i)]<=0. || !k[(i,i)].is_finite(){return None;}scale[i]=k[(i,i)].sqrt();}
        let mut old=X::zeros();old[0]=rr[0].normal.dot(&rr[0].impulse);
        for i in 0..3 {old[1+i]=rr[1].impulse[i];old[4+i]=rr[2].impulse[i];old[7+i]=rr[1].torque[i]+rr[2].torque[i];}
        let n=rr[1].normal;
        let axis=if n.x.abs()<=n.y.abs() && n.x.abs()<=n.z.abs(){V::x()}else if n.y.abs()<=n.z.abs(){V::y()}else{V::z()};
        let t=n.cross(&axis).try_normalize(0.)?;
        Some(Self {rows,body,order,free,response,k,constant,old,scale,n,tangent:[t,n.cross(&t)],plane:M::identity()-n*n.transpose()})
    }
    fn equations(&self,x:X)->Option<(X,K)> {
        let v=self.constant+self.k*x;
        let weak_v=V::new(v[1],v[2],v[3]);let strong_v=V::new(v[4],v[5],v[6]);let spin=V::new(v[7],v[8],v[9]);
        let weak_p=V::new(x[1],x[2],x[3]);let strong_p=V::new(x[4],x[5],x[6]);let torque=V::new(x[7],x[8],x[9]);
        let slip=self.plane*weak_v;let slip_length=slip.norm();let roll=self.plane*spin;let roll_length=roll.norm();
        if slip_length==0. || roll_length==0. {return None;}
        let slip_dir=slip/slip_length;let roll_dir=roll/roll_length;
        let load=self.n.dot(&weak_p);let total=self.n.dot(&(weak_p+strong_p));
        let mut f=X::zeros();let mut j=K::zeros();
        f[0]=v[0]+self.rows[self.order[0]].approach_speed;f[1]=self.n.dot(&weak_v);
        for i in 0..3 {f[2+i]=strong_v[i];}
        f[7]=self.n.dot(&spin);
        for i in 0..2 {f[5+i]=self.tangent[i].dot(&(weak_p+slip_dir*load));f[8+i]=self.tangent[i].dot(&(torque+roll_dir*(0.5*total)));}
        for col in 0..10 {
            let dv=V::new(self.k[(1,col)],self.k[(2,col)],self.k[(3,col)]);
            let ds=V::new(self.k[(7,col)],self.k[(8,col)],self.k[(9,col)]);
            let dp=V::from_fn(|i,_|if col==1+i {1.}else{0.});
            let dt=V::from_fn(|i,_|if col==7+i {1.}else{0.});
            let dl=self.n.dot(&dp);let dtotal=dl+if (4..7).contains(&col){self.n[col-4]}else{0.};
            let dslip=(M::identity()-slip_dir*slip_dir.transpose())*(self.plane*dv)/slip_length;
            let droll=(M::identity()-roll_dir*roll_dir.transpose())*(self.plane*ds)/roll_length;
            j[(0,col)]=self.k[(0,col)];j[(1,col)]=self.n.dot(&dv);j[(7,col)]=self.n.dot(&ds);
            for i in 0..3 {j[(2+i,col)]=self.k[(4+i,col)];}
            for i in 0..2 {j[(5+i,col)]=self.tangent[i].dot(&(dp+slip_dir*dl+dslip*load));j[(8+i,col)]=self.tangent[i].dot(&(dt+roll_dir*(0.5*dtotal)+droll*(0.5*total)));}
        }
        (f.iter().chain(j.iter()).all(|v|v.is_finite())).then_some((f,j))
    }
    fn proposal(&self,x:X)->Option<(Solution,f64,f64,bool)> {
        let weak=V::new(x[1],x[2],x[3]);let strong=V::new(x[4],x[5],x[6]);let torque=V::new(x[7],x[8],x[9]);
        let loads=[self.n.dot(&weak),self.n.dot(&strong)];let total=loads[0]+loads[1];
        if total==0. || !total.is_finite(){return None;}
        let mut p=vec![(V::zeros(),V::zeros());3];
        p[self.order[0]]=(self.rows[self.order[0]].normal*x[0],V::zeros());
        p[self.order[1]]=(weak,torque*(loads[0]/total));p[self.order[2]]=(strong,torque*(loads[1]/total));
        let velocity=self.free+self.response*x;
        let (residual,excess)=validation(self.rows,self.body,velocity,&p);
        let magnitude=p.iter().map(|(a,b)|a.norm()+b.norm()).sum::<f64>();
        let accepted=x[0]>0. && loads.iter().all(|l|*l>0.) && residual<=1e-6
            && excess<=64.*f64::EPSILON*(1.+magnitude);
        Some((Solution{impulses:p,velocity,residual},residual,excess,accepted))
    }
}

fn one(chart:&Chart<'_>,limit:usize)->(Option<Solution>,usize,serde_json::Value) {
    let Some((mut f,mut j))=chart.equations(chart.old) else{return (None,0,serde_json::json!({"reason":"undefined finite chart"}));};
    let mut calls=1;let mut row_scale=X::zeros();
    for i in 0..10 {
        let norm=(0..10).map(|k|(j[(i,k)]/chart.scale[k]).powi(2)).sum::<f64>().sqrt();
        if norm==0. || !norm.is_finite(){return (None,calls,serde_json::json!({"reason":"singular chart scale"}));}
        row_scale[i]=1./norm;
    }
    let mut y=chart.old.component_mul(&chart.scale);
    let mut last_residual=f64::INFINITY;let mut last_excess=f64::INFINITY;
    let mut accepted=None;
    'outer: while calls<limit {
        let scaled=f.component_mul(&row_scale);let merit=scaled.norm_squared();
        let matrix=K::from_fn(|i,k|row_scale[i]*j[(i,k)]/chart.scale[k]);
        let Some(direction)=matrix.full_piv_lu().solve(&(-scaled)) else{break;};
        if !direction.iter().all(|v|v.is_finite()){break;}
        let mut fraction=1.;
        while calls<limit {
            let trial=y+direction*fraction;
            if trial==y {break 'outer;}
            calls+=1;
            if let Some((next_f,next_j))=chart.equations(trial.component_div(&chart.scale)) {
                if next_f.component_mul(&row_scale).norm_squared()<merit {
                    y=trial;f=next_f;j=next_j;
                    if calls>=limit {break 'outer;}
                    calls+=1; // Charge ORIGINAL-map/cone validation to the same budget.
                    if let Some((solution,residual,excess,valid))=chart.proposal(y.component_div(&chart.scale)) {
                        last_residual=residual;last_excess=excess;
                        if valid {accepted=Some(solution);break 'outer;}
                    }
                    continue 'outer;
                }
            }
            fraction*=0.5;
            if fraction==0. {break 'outer;}
        }
    }
    let trace=serde_json::json!({"mode_order_speculative_sliding_sticking":chart.order,
        "calls":calls,"ceiling":limit,"accepted_original_map":accepted.is_some(),
        "last_original_map_norm":last_residual.is_finite().then_some(last_residual),
        "last_cone_excess":last_excess.is_finite().then_some(last_excess)});
    (accepted,calls,trace)
}

// Test-only local-island integration. ALL trial/map calls consume the existing
//256 local budget. On failure the caller may use ONLY the remaining PGS budget.
// A rejected proposal is fail-atomic: physical state/cache impulses are restored.
pub(super) fn step(robot:&mut Robot,bodies:&mut[Body],pile_empty:bool,limit:usize)->(usize,Option<f64>){
    if !enabled() || !normal_block::enabled() || robot.legacy || !pile_empty || robot.rows.is_empty(){return (0,None);}
    assert_eq!(limit,256,"no convergence-probe/quality override in active-chart test");
    let target=robot.rows[0].slot.1;if target>=bodies.len(){return (0,None);}
    let result=if DUAL.with(|v|v.get()){solve_multiplier(&robot.rows,&bodies[target],robot.dq)}else{solve(&robot.rows,&bodies[target],robot.dq)};
    let mut calls=result.calls;
    if result.no_op {note(calls,false,true,false,0.);return (calls,result.residual);}
    let Some(solution)=result.solution else{note(calls,false,false,false,0.);return (calls,None);};
    if calls>=limit {note(calls,false,false,false,0.);return (calls,None);}
    let old_v=bodies[target].velocity;let old_w=bodies[target].spin;let old_dq=robot.dq;
    let old:Vec<_>=robot.rows.iter().map(|r|(r.impulse,r.torque)).collect();
    for (row,(impulse,torque)) in robot.rows.iter_mut().zip(&solution.impulses){
        let dp=*impulse-row.impulse;let dt=*torque-row.torque;let body=&mut bodies[row.slot.1];
        body.apply(row.arm,dp);body.spin+=body.inverse_inertia*dt;
        robot.dq-=row.response.transpose()*dp+row.spin_response.transpose()*dt;
        row.impulse=*impulse;row.torque=*torque;
    }
    let actual=state(&bodies[target],robot.dq);
    let affine=(actual-solution.velocity).amax();
    let (residual,excess)=validation(&robot.rows,&bodies[target],actual,&solution.impulses);calls+=1;
    let magnitude=solution.impulses.iter().map(|(a,b)|a.norm()+b.norm()).sum::<f64>();
    let valid=residual<=1e-6 && excess<=64.*f64::EPSILON*(1.+magnitude)
        && affine<=4096.*f64::EPSILON*(1.+solution.velocity.amax());
    if !valid {
        bodies[target].velocity=old_v;bodies[target].spin=old_w;robot.dq=old_dq;
        for (r,(p,t)) in robot.rows.iter_mut().zip(old){r.impulse=p;r.torque=t;}
        note(calls,false,false,true,0.);return (calls,None);
    }
    note(calls,true,false,false,residual);
    assert!(calls<=limit);
    (calls,Some(residual))
}

pub(super) fn solve(rows:&[Row],body:&Body,dq:Q)->Report {solve_method(rows,body,dq,Method::Velocity,256,false)}
pub(super) fn solve_multiplier(rows:&[Row],body:&Body,dq:Q)->Report {solve_method(rows,body,dq,Method::Multiplier,256,false)}
pub(super) fn solve_hybrid_chart(rows:&[Row],body:&Body,dq:Q,remaining:usize)->Report {
    solve_method(rows,body,dq,Method::Velocity,remaining,true)
}
pub(super) fn current_check(rows:&[Row],body:&Body,dq:Q)->(f64,f64,f64){
    let p:Vec<_>=rows.iter().map(|r|(r.impulse,r.torque)).collect();
    let (norm,excess)=validation(rows,body,state(body,dq),&p);
    let magnitude=p.iter().map(|(a,b)|a.norm()+b.norm()).sum::<f64>();
    (norm,excess,64.*f64::EPSILON*(1.+magnitude))
}
pub(super) fn hybrid_eligible(rows:&[Row],body:&Body)->bool{
    if rows.len()!=3 || body.inverse_mass<=0. || rows[0].slot.1==0
        || rows.iter().any(|r|r.slot.1!=rows[0].slot.1 || r.slot.0<4){return false;}
    let actual:Vec<_>=rows.iter().filter(|r|r.approach_speed==0.).collect();
    let speculative=rows.iter().filter(|r|r.approach_speed>0.).count();
    if actual.len()!=2 || speculative!=1{return false;}
    let (a,b)=(actual[0],actual[1]);
    a.slot.0==b.slot.0 && a.normal==b.normal && a.angular==b.angular && a.spin_response==b.spin_response
        && actual.iter().all(|r|r.normal.dot(&r.impulse)>0.)
}
pub(super) fn geometry_structural(rows:&[Row],body:&Body)->bool{
    if rows.len()!=3 || body.inverse_mass<=0. || rows[0].slot.1==0
        || rows.iter().any(|r|r.slot.1!=rows[0].slot.1 || r.slot.0<4){return false;}
    let actual:Vec<_>=rows.iter().filter(|r|r.approach_speed==0.).collect();
    if actual.len()!=2 || rows.iter().filter(|r|r.approach_speed>0.).count()!=1{return false;}
    let (a,b)=(actual[0],actual[1]);
    a.slot.0==b.slot.0 && a.normal==b.normal && a.angular==b.angular && a.spin_response==b.spin_response
}
// Caller has already paid for the original-state no-op/map check. This factory
// performs only conditional, finite geometry-law candidates; no root seed.
pub(super) fn solve_geometry_modes(rows:&[Row],body:&Body,dq:Q,budget:usize)->Report{
    assert!(budget<=256);let mut report=Report{solution:None,no_op:false,calls:0,traces:vec![],residual:None};
    if !geometry_structural(rows,body){return report;}
    let spec=(0..3).find(|i|rows[*i].approach_speed>0.).unwrap();
    let mut actual:Vec<_>=(0..3).filter(|i|rows[*i].approach_speed==0.).collect();
    let utilization=|i:usize|{let r=&rows[i];let l=r.normal.dot(&r.impulse);if l>0.{(r.impulse-r.normal*l).norm()/l}else{0.}};
    actual.sort_by(|i,j|utilization(*j).total_cmp(&utilization(*i)));
    for order in [[spec,actual[0],actual[1]],[spec,actual[1],actual[0]]]{
        if report.calls>=budget{break;}
        let Some(chart)=Chart::new(rows,body,dq,order)else{
            report.calls+=1;report.traces.push(serde_json::json!({"geometry_applicable":false,
                "calls":1,"reason":"invalid ORIGINAL operator response units","mode_order_speculative_sliding_sticking":order}));continue;};
        let (solution,calls,trace)=geometry::one(&chart,budget-report.calls);
        report.calls+=calls;report.traces.push(trace);
        if report.solution.is_none(){report.residual=solution.as_ref().map(|s|s.residual);report.solution=solution;}
    }
    assert!(report.calls<=budget);report
}

pub(super) fn solve_geometry_all_modes(rows:&[Row],body:&Body,dq:Q,budget:usize)->Report{
    assert!(budget<=256);let mut report=Report{solution:None,no_op:false,calls:0,traces:vec![],residual:None};
    if !geometry_structural(rows,body){return report;}
    let spec=(0..3).find(|i|rows[*i].approach_speed>0.).unwrap();
    let mut actual:Vec<_>=(0..3).filter(|i|rows[*i].approach_speed==0.).collect();
    let utilization=|i:usize|{let r=&rows[i];let l=r.normal.dot(&r.impulse);if l>0.{(r.impulse-r.normal*l).norm()/l}else{0.}};
    actual.sort_by(|i,j|utilization(*j).total_cmp(&utilization(*i)));
    for order in [[spec,actual[0],actual[1]],[spec,actual[1],actual[0]]]{
        if report.calls>=budget{break;}
        let Some(chart)=Chart::new(rows,body,dq,order)else{
            report.calls+=1;report.traces.push(serde_json::json!({"calls":1,"geometry_applicable":false,
                "reason":"invalid ORIGINAL operator response units","mode_order_speculative_sliding_sticking":order}));continue;};
        let (solution,calls,trace)=geometry_extended::one(&chart,budget-report.calls);
        report.calls+=calls;report.traces.push(trace);
        if report.solution.is_none(){report.residual=solution.as_ref().map(|s|s.residual);report.solution=solution;}
    }
    assert!(report.calls<=budget);report
}

pub(super) fn multiplier_derivatives(rows:&[Row],body:&Body,dq:Q)->Vec<f64>{
    let spec:Vec<_>=(0..rows.len()).filter(|i|rows[*i].approach_speed>0.).collect();
    let actual:Vec<_>=(0..rows.len()).filter(|i|rows[*i].approach_speed==0.).collect();
    if spec.len()!=1 || actual.len()!=2{return vec![];}
    [[spec[0],actual[0],actual[1]],[spec[0],actual[1],actual[0]]].iter()
        .map(|order|multiplier::derivative_error(&Chart::new(rows,body,dq,*order).unwrap()).unwrap()).collect()
}
fn solve_method(rows:&[Row],body:&Body,dq:Q,method:Method,budget:usize,first_admissible:bool)->Report {
    assert!(budget<=256);
    let mut report=Report{solution:None,no_op:false,calls:0,traces:vec![],residual:None};
    if budget==0{return report;}
    if rows.len()!=3 || body.inverse_mass<=0. || rows[0].slot.1==0
        || rows.iter().any(|r|r.slot.1!=rows[0].slot.1 || r.slot.0<4) {return report;}
    let spec:Vec<_>=(0..3).filter(|i|rows[*i].approach_speed>0.).collect();
    let mut actual:Vec<_>=(0..3).filter(|i|rows[*i].approach_speed==0.).collect();
    if spec.len()!=1 || actual.len()!=2 {return report;}
    let (a,b)=(&rows[actual[0]],&rows[actual[1]]);
    if a.slot.0!=b.slot.0 || a.normal!=b.normal || a.angular!=b.angular || a.spin_response!=b.spin_response {return report;}
    let original:Vec<_>=rows.iter().map(|r|(r.impulse,r.torque)).collect();
    let (residual,excess)=validation(rows,body,state(body,dq),&original);report.calls=1;
    let magnitude=original.iter().map(|(a,b)|a.norm()+b.norm()).sum::<f64>();
    if residual<=1e-6 && excess<=64.*f64::EPSILON*(1.+magnitude) {report.no_op=true;report.residual=Some(residual);return report;}
    let utilization=|i:usize| {let r=&rows[i];let l=r.normal.dot(&r.impulse);(l,(r.impulse-r.normal*l).norm()/l)};
    if actual.iter().any(|i|utilization(*i).0<=0.) {return report;}
    actual.sort_by(|i,j|utilization(*j).1.total_cmp(&utilization(*i).1));
    for order in [[spec[0],actual[0],actual[1]],[spec[0],actual[1],actual[0]]] {
        let Some(chart)=Chart::new(rows,body,dq,order) else{continue;};
        let quota=(budget-report.calls).min(128);
        if quota==0 {break;}
        let (solution,calls,trace)=match method{Method::Velocity=>one(&chart,quota),Method::Multiplier=>multiplier::one(&chart,quota)};
        report.calls+=calls;report.traces.push(trace);
        if report.solution.is_none(){report.residual=solution.as_ref().map(|s|s.residual);report.solution=solution;}
        if first_admissible && report.solution.is_some(){break;}
    }
    assert!(report.calls<=budget);
    report
}
