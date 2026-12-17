//! Bounded TEST-ONLY producing-stage integration of parent-qualified a1a0767.
//! No numeric packets/root witnesses/target/tick selectors or runtime setting.
use super::*;
use serde_json::{json,Value};
thread_local!{
    static ENABLED:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static EVENTS:std::cell::RefCell<Vec<Value>>=const{std::cell::RefCell::new(Vec::new())};
}
pub(super) fn configure(on:bool){ENABLED.with(|v|v.set(on));EVENTS.with(|v|v.borrow_mut().clear());}
pub(super) fn enabled()->bool{ENABLED.with(|v|v.get())}

struct State{bodies:Vec<(V,V)>,dq:Q,impulses:Vec<(V,V)>}
impl State{
    fn save(r:&Robot,b:&[Body])->Self{Self{bodies:b.iter().map(|b|(b.velocity,b.spin)).collect(),dq:r.dq,
        impulses:r.rows.iter().map(|r|(r.impulse,r.torque)).collect()}}
    fn restore(&self,r:&mut Robot,b:&mut[Body]){
        for (b,(v,w)) in b.iter_mut().zip(&self.bodies){b.velocity=*v;b.spin=*w;}
        r.dq=self.dq;for (r,(p,t)) in r.rows.iter_mut().zip(&self.impulses){r.impulse=*p;r.torque=*t;}
    }
    fn exact(&self,r:&Robot,b:&[Body])->bool{
        let same=|a:&V,b:&V|a.iter().zip(b.iter()).all(|(a,b)|a.to_bits()==b.to_bits());
        self.bodies.len()==b.len()&&self.impulses.len()==r.rows.len()
            &&self.bodies.iter().zip(b).all(|((v,w),b)|same(v,&b.velocity)&&same(w,&b.spin))
            &&self.dq.iter().zip(r.dq.iter()).all(|(a,b)|a.to_bits()==b.to_bits())
            &&self.impulses.iter().zip(&r.rows).all(|((p,t),r)|same(p,&r.impulse)&&same(t,&r.torque))
    }
}
fn finite(r:&Robot,b:&[Body])->bool{
    b.iter().all(|b|b.velocity.iter().chain(b.spin.iter()).all(|v|v.is_finite()))
        &&r.q.iter().chain(r.dq.iter()).all(|v|v.is_finite())
        &&r.rows.iter().all(|r|r.impulse.iter().chain(r.torque.iter()).all(|v|v.is_finite()))
}
fn cone_rows(r:&Robot)->bool{
    r.rows.iter().all(|r|{
        let load=r.normal.dot(&r.impulse);let axial=r.normal.dot(&r.torque);
        let bound=64.*f64::EPSILON*(1.+r.impulse.norm()+r.torque.norm());
        let common=load>=-bound&&(r.impulse-r.normal*load).norm()<=load+bound;
        common&&if r.approach_speed>0.{(r.impulse-r.normal*load).norm()<=bound&&r.torque.norm()<=bound}
            else{axial.abs()<=5.*load+bound&&(r.torque-r.normal*axial).norm()<=row_sweep::roll_mm()*load+bound}
    })
}
fn record(event:Value){EVENTS.with(|v|v.borrow_mut().push(event));}

// None means DEFAULT OFF: preserve original path, including its budgets/counters.
// Some((charged,None)) permits only remaining-budget ORIGINAL fallback.
// Some((charged,Some(norm))) prohibits fallback, including rejected applicable modes.
pub(super) fn step(r:&mut Robot,b:&mut[Body],pile_empty:bool,limit:usize)->Option<(usize,Option<f64>)>{
    if !enabled(){return None;}
    assert_eq!(limit,256,"no local ceiling/quality override in frozen integration");
    assert!(!active_chart::enabled()&&!angular_block::enabled()&&!normal_block::project_warm_enabled());
    let target=r.rows.first().map(|r|r.slot.1);
    let structural=!r.legacy&&pile_empty&&target.is_some_and(|t|t<b.len()&&active_chart::geometry_structural(&r.rows,&b[t]));
    let mut event=json!({"structural_eligible":structural,"pile_local_empty":pile_empty,
        "row_count":r.rows.len(),"body_id_diagnostic_only":target,"factory_attempts":0,
        "basis_applicable":false,"original_no_op":false,"mode_calls":0,"mode_traces":[],
        "candidate_applied":false,"admitted":false,"applicable_rejection":false,
        "postcheck_rejection":false,"verification_restore":false,"pretrial_rollback":false,
        "all_restorations_bit_exact":true,"initial_map_checks":0,"final_map_affine_checks":0,
        "original_native_checks":0,"charged_before_fallback":0,"local_ceiling":limit,"global_ceiling":24});
    if !structural{event["status"]=json!("unsupported_structure");record(event);return Some((0,None));}
    let target=target.unwrap();let original=State::save(r,b);
    let free=active_chart::affine_free_velocity(&r.rows,&b[target],r.dq);
    let (initial,cone,bound)=active_chart::current_check(&r.rows,&b[target],r.dq);
    let mut calls=1;event["initial_map_checks"]=json!(1);event["initial_original_map_norm"]=json!(initial);
    let no_op=initial.is_finite()&&initial<=1e-6&&cone<=bound&&cone_rows(r)&&finite(r,b);
    event["original_no_op"]=json!(no_op);
    let mut expected=None;
    if !no_op{
        event["factory_attempts"]=json!(1);
        let report=active_chart::solve_geometry_modes(&r.rows,&b[target],r.dq,254-calls);
        calls+=report.calls;event["mode_calls"]=json!(report.calls);
        let applicable=report.traces.iter().any(|t|t["geometry_applicable"]==true);
        event["basis_applicable"]=json!(applicable);event["mode_traces"]=json!(report.traces);
        let Some(solution)=report.solution else{
            event["status"]=json!(if applicable{"applicable_modes_rejected"}else{"unsupported_basis"});
            event["applicable_rejection"]=json!(applicable);event["charged_before_fallback"]=json!(calls);
            let exact=original.exact(r,b);event["all_restorations_bit_exact"]=json!(exact);assert!(exact);
            record(event);return Some((calls,applicable.then_some(initial)));
        };
        expected=Some(solution.velocity.iter().copied().collect::<Vec<_>>());
        for (row,(p,t)) in r.rows.iter_mut().zip(solution.impulses){
            let dp=p-row.impulse;let dt=t-row.torque;let body=&mut b[row.slot.1];
            body.apply(row.arm,dp);body.spin+=body.inverse_inertia*dt;
            r.dq-=row.response.transpose()*dp+row.spin_response.transpose()*dt;
            row.impulse=p;row.torque=t;
        }
        event["candidate_applied"]=json!(true);
    }
    let (map,cone,bound)=active_chart::current_check(&r.rows,&b[target],r.dq);
    let final_free=active_chart::affine_free_velocity(&r.rows,&b[target],r.dq);
    let affine=free.iter().zip(&final_free).map(|(a,b)|(a-b).abs()).fold(0.,f64::max);
    let affine_bound=4096.*f64::EPSILON*(1.+free.iter().map(|x|x.abs()).fold(0.,f64::max));
    let actual:Vec<_>=b[target].velocity.iter().chain(b[target].spin.iter()).chain(r.dq.iter()).copied().collect();
    let prediction_error=expected.as_ref().map_or(0.,|v|v.iter().zip(&actual).map(|(a,b)|(a-b).abs()).fold(0.,f64::max));
    let prediction_bound=4096.*f64::EPSILON*(1.+actual.iter().map(|x|x.abs()).fold(0.,f64::max));
    calls+=1;event["final_map_affine_checks"]=json!(1);
    let pre_native=map.is_finite()&&map<=1e-6&&cone<=bound&&cone_rows(r)&&finite(r,b)
        &&affine<=affine_bound&&prediction_error<=prediction_bound;
    event["final_original_map_norm"]=json!(map);event["original_cone_excess"]=json!(cone);
    event["cone_roundoff_bound"]=json!(bound);event["per_row_original_cones_passed"]=json!(cone_rows(r));
    event["affine_free_velocity_drift"]=json!(affine);event["affine_roundoff_bound"]=json!(affine_bound);
    event["candidate_velocity_prediction_error"]=json!(prediction_error);event["prediction_roundoff_bound"]=json!(prediction_bound);
    let mut admitted=false;
    if pre_native{
        let candidate=State::save(r,b);
        let checked=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||normal_block::without_block(||r.sweep(b))));
        calls+=1;event["original_native_checks"]=json!(1);
        if let Ok(squared)=checked{
            let norm=squared.sqrt();admitted=norm.is_finite()&&norm<=1e-6&&finite(r,b);
            event["original_native_update_norm"]=json!(norm);
        }else{event["original_native_panicked"]=json!(true);}
        candidate.restore(r,b);let exact=candidate.exact(r,b);assert!(exact);
        event["verification_restore"]=json!(true);event["all_restorations_bit_exact"]=json!(exact);
    }
    if !admitted{
        original.restore(r,b);let exact=original.exact(r,b);assert!(exact);
        event["pretrial_rollback"]=json!(true);event["all_restorations_bit_exact"]=json!(exact);
        event["postcheck_rejection"]=json!(true);
    }
    event["admitted"]=json!(admitted);event["status"]=json!(if admitted{if no_op{"original_noop_admitted"}else{"finite_admitted"}}else{"postcheck_rejected"});
    event["charged_before_fallback"]=json!(calls);assert!(calls<=limit);
    record(event);Some((calls,Some(if admitted{map}else{initial})))
}

pub(super) fn finish(fallback_sweeps:usize,residual:f64){
    EVENTS.with(|v|{
        let mut events=v.borrow_mut();let e=events.last_mut().unwrap();
        let charged=e["charged_before_fallback"].as_u64().unwrap() as usize;
        let total=charged+fallback_sweeps;assert!(total<=256);
        e["fallback_original_sweeps"]=json!(fallback_sweeps);e["total_local_work"]=json!(total);
        e["returned_residual_norm"]=json!(residual);
        assert!(!((e["applicable_rejection"]==true||e["postcheck_rejection"]==true)&&fallback_sweeps>0));
    });
}
pub(super) fn event_count()->usize{EVENTS.with(|v|v.borrow().len())}
pub(super) fn stats()->Value{
    EVENTS.with(|v|{
        let e=v.borrow();let count=|key:&str|e.iter().filter(|v|v[key]==true).count();
        let attempts=e.iter().map(|v|v["factory_attempts"].as_u64().unwrap()).sum::<u64>();
        let maximum=e.iter().map(|v|v["total_local_work"].as_u64().unwrap()).max().unwrap_or(0);
        json!({"enabled":enabled(),"local_stages":e.len(),"structural_eligible":count("structural_eligible"),
            "basis_applicable":count("basis_applicable"),"original_no_op":count("original_no_op"),
            "factory_attempts":attempts,"admitted":count("admitted"),"applicable_rejections":count("applicable_rejection"),
            "postcheck_rejections":count("postcheck_rejection"),"verification_restores":count("verification_restore"),
            "pretrial_rollbacks":count("pretrial_rollback"),"all_restorations_bit_exact":e.iter().all(|v|v["all_restorations_bit_exact"]==true),
            "maximum_total_local_work":maximum,"local_ceiling_unchanged":256,"global_ceiling_unchanged":24,
            "qualification_checks_passed":count("applicable_rejection")==0&&count("postcheck_rejection")==0&&maximum<=256,
            "events":&*e})
    })
}
