//! Test-only frozen numeric constraints for the retained target52 transition.
//! No runtime World archive or foreign snapshot input; observers only.
use super::*;

thread_local! {
    static CONTEXT: std::cell::RefCell<Option<(usize,String)>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn set(step: Option<usize>, label: &str) {
    CONTEXT.with(|c| *c.borrow_mut() = step.map(|s|(s,label.to_owned())));
}

fn decoded(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| {
        let text=v.as_str().unwrap().strip_prefix("f64:").unwrap();
        let x=f64::from_bits(u64::from_str_radix(text,16).unwrap());
        assert!(x.is_finite());
        x
    }).collect()
}

fn load_numeric(robot: &mut Robot, packet: &serde_json::Value) -> Vec<Body> {
    assert_eq!(packet["schema"],"legophys-target52-linearized-constraints-v1");
    assert_eq!(packet["pile_rows"],0);
    robot.dq=Q::from_column_slice(&decoded(&packet["dq"]));
    robot.rows=packet["rows"].as_array().unwrap().iter().map(|r| {
        let slot: (usize,usize,usize,usize)=serde_json::from_value(r["slot"].clone()).unwrap();
        Row { approach_speed:decoded(&r["approach_speed"])[0],gap:decoded(&r["gap"])[0],slot,
            normal:V::from_column_slice(&decoded(&r["normal"])),arm:V::from_column_slice(&decoded(&r["arm"])),
            jac:Jacobian::from_column_slice(&decoded(&r["jac"])),response:Jacobian::from_column_slice(&decoded(&r["response"])),
            angular:Jacobian::from_column_slice(&decoded(&r["angular"])),spin_response:Jacobian::from_column_slice(&decoded(&r["spin_response"])),
            k:M::from_column_slice(&decoded(&r["k"])),impulse:V::from_column_slice(&decoded(&r["impulse"])),
            torque:V::from_column_slice(&decoded(&r["torque"])) }
    }).collect();
    let bodies:Vec<_>=packet["bodies"].as_array().unwrap().iter().map(|b|Body {
        velocity:V::from_column_slice(&decoded(&b["velocity"])),spin:V::from_column_slice(&decoded(&b["spin"])),
        inverse_mass:decoded(&b["inverse_mass"])[0],inverse_inertia:M::from_column_slice(&decoded(&b["inverse_inertia"]))
    }).collect();
    bodies
}

pub(super) fn replay_root(robot: &mut Robot, packet: &serde_json::Value, witness: &serde_json::Value) {
    assert_eq!(witness["schema"],"original-mixed-root-numeric-witness-v1");
    let mut bodies=load_numeric(robot,packet);
    let root=decoded(&witness["impulses"]);
    let mut offset=0;
    let mut max_cone_excess=0f64;
    for r in &mut robot.rows {
        let (impulse,torque)=if r.approach_speed>0. {
            let p=r.normal*root[offset];offset+=1;(p,V::zeros())
        } else {
            let p=V::from_column_slice(&root[offset..offset+3]);
            let t=V::from_column_slice(&root[offset+3..offset+6]);offset+=6;(p,t)
        };
        let load=r.normal.dot(&impulse);
        let tangent=(impulse-r.normal*load).norm();
        let axial=r.normal.dot(&torque);
        let rolling=(torque-r.normal*axial).norm();
        max_cone_excess=max_cone_excess.max(-load).max(tangent-load)
            .max(rolling-0.5*load).max(axial.abs()-5.*load);
        assert!(max_cone_excess<=64.*f64::EPSILON*(1.+impulse.norm()+torque.norm()));
        let body=&mut bodies[r.slot.1];
        let dp=impulse-r.impulse;let dt=torque-r.torque;
        body.apply(r.arm,dp);body.spin+=body.inverse_inertia*dt;
        robot.dq-=r.response.transpose()*dp+r.spin_response.transpose()*dt;
        r.impulse=impulse;r.torque=torque;
    }
    assert_eq!(offset,root.len());
    let target=robot.rows[0].slot.1;
    let state:Vec<_>=bodies[target].velocity.iter().chain(bodies[target].spin.iter()).chain(robot.dq.iter()).copied().collect();
    let expected=decoded(&witness["generalized_velocity"]);
    let affine_error=state.iter().zip(&expected).map(|(a,b)|(a-b).abs()).fold(0.,f64::max);
    assert!(affine_error<1e-8);
    normal_block::test_config(false);
    angular_block::configure(false);
    let squared_residual=robot.sweep(&mut bodies); // ONE original native sweep, never a repair loop.
    let residual=squared_residual.sqrt(); // Same norm returned by ordinary solve_with.
    normal_block::test_config(true);
    println!("TARGET52_ORIGINAL_ROOT {}",serde_json::json!({
        "original_native_first_sweep":residual,"threshold_unchanged":1e-6,
        "accepted":residual<=1e-6,"affine_velocity_reconstruction_error":affine_error,
        "maximum_cone_excess_roundoff":max_cone_excess,
        "original_body_spin_rad_s":[state[3],state[4],state[5]],
        "row_count":robot.rows.len(),"pile_rows":0,"runtime_snapshot_input":false,
        "world_step_or_task_outcome_claim":false
    }));
    assert!(residual<=1e-6,"oracle root failed ONE original native sweep");
}

pub(super) fn native_chart(robot:&mut Robot,packet:&serde_json::Value,comparison:&serde_json::Value,dual:bool) {
    let bodies=load_numeric(robot,packet);
    let body=&bodies[robot.rows[0].slot.1];
    let result=if dual{active_chart::solve_multiplier(&robot.rows,body,robot.dq)}else{active_chart::solve(&robot.rows,body,robot.dq)};
    if dual && !result.no_op {
        let errors=active_chart::multiplier_derivatives(&robot.rows,body,robot.dq);
        println!("MULTIPLIER_DERIVATIVE_CONTROL {errors:?}");
        assert_eq!(errors.len(),2);assert!(errors.iter().all(|e|*e<1e-5));
    }
    println!("NATIVE_ACTIVE_CHART {}",serde_json::json!({"calls":result.calls,
        "no_op":result.no_op,"accepted":result.solution.is_some(),"traces":result.traces}));
    assert!(result.calls<=256);
    let (p,u)=if result.no_op {
        let u:Vec<_>=body.velocity.iter().chain(body.spin.iter()).chain(robot.dq.iter()).copied().collect();
        (robot.rows.iter().map(|r|(r.impulse,r.torque)).collect::<Vec<_>>(),u)
    } else {
        let solution=result.solution.expect("native finite charts failed original map");
        let expected=decoded(&comparison["generalized_velocity"]);
        let error=solution.velocity.iter().zip(&expected).map(|(a,b)|(a-b).abs()).fold(0.,f64::max);
        assert!(error<1e-8,"independent chart physical velocity mismatch {error}");
        assert_eq!(result.traces.iter().filter(|v|v["accepted_original_map"]==true).count(),1);
        (solution.impulses,solution.velocity.iter().copied().collect())
    };
    let mut impulses=Vec::new();
    for (r,(p,t)) in robot.rows.iter().zip(p) {
        if r.approach_speed>0. {impulses.push(r.normal.dot(&p));}
        else {impulses.extend(p.iter().chain(t.iter()).copied());}
    }
    let witness=serde_json::json!({"schema":"original-mixed-root-numeric-witness-v1",
        "impulses":bits(impulses),"generalized_velocity":bits(u)});
    replay_root(robot,packet,&witness);
}

pub(super) fn original_pgs_trace(robot:&mut Robot,packet:&serde_json::Value,path:&std::path::Path){
    use std::io::Write;
    // Refuse to overwrite any prior single-path causal experiment BEFORE work.
    let mut output=std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();
    let mut bodies=load_numeric(robot,packet);let target=robot.rows[0].slot.1;
    assert!(robot.rows.iter().all(|r|r.slot.1==target && r.slot.0>=4));
    let actual_links:std::collections::BTreeSet<_>=robot.rows.iter().filter(|r|r.approach_speed==0.).map(|r|r.slot.0).collect();
    assert!(actual_links.len()<=1,"paired-squeeze eligibility outside frozen cohort contract");
    assert!(!robot.legacy);
    normal_block::test_config(false);angular_block::configure(false);active_chart::configure(false);
    let initial_free=active_chart::affine_free_velocity(&robot.rows,&bodies[target],robot.dq);
    let mut points=Vec::new();let mut max_drift=0f64;let mut completed=0usize;let mut native_stop=false;
    let mut initial=active_chart::law_observation(&robot.rows,&bodies[target],robot.dq);
    initial["sweep"]=serde_json::json!(0);initial["remaining_work_without_diagnostics"]=serde_json::json!(256);
    initial["native_sweep_update_norm"]=serde_json::Value::Null;
    initial["affine_free_velocity_drift"]=serde_json::json!(0.);points.push(initial);
    for sweep in 1..=256 {
        let squared=robot.sweep(&mut bodies); // ONE unchanged original native sweep.
        let mut observation=active_chart::law_observation(&robot.rows,&bodies[target],robot.dq);
        let free=active_chart::affine_free_velocity(&robot.rows,&bodies[target],robot.dq);
        let drift=free.iter().zip(&initial_free).map(|(a,b)|(a-b).abs()).fold(0.,f64::max);max_drift=max_drift.max(drift);
        observation["sweep"]=serde_json::json!(sweep);
        observation["remaining_work_without_diagnostics"]=serde_json::json!(256-sweep);
        observation["native_sweep_update_norm"]=serde_json::json!(squared.sqrt());
        observation["affine_free_velocity_drift"]=serde_json::json!(drift);points.push(observation);completed=sweep;
        if squared<=1e-12 {native_stop=true;break;}
    }
    let result=serde_json::json!({"schema":"original-pgs-single-path-v1","source_label":packet["label"],
        "source_stage":packet["stage"],"source_pick_step":packet["pick_step"],
        "original_native_sweeps":completed,"existing_sweep_ceiling":256,"native_update_stop_met":native_stop,
        "native_update_tolerance_unchanged":1e-6,"diagnostic_map_observations":points.len(),
        "diagnostic_overhead_not_free_hybrid_work":true,"chart_calls":0,"prefixes_tested_with_chart":0,
        "world_steps":0,"foreign_snapshot_input":false,"experimental_blocks_disabled":true,
        "maximum_affine_free_velocity_drift":max_drift,"points":points});
    output.write_all((serde_json::to_string_pretty(&result).unwrap()+"\n").as_bytes()).unwrap();
    println!("ORIGINAL_PGS_PATH {}",serde_json::json!({"path":path,"sweeps":completed,
        "native_stop":native_stop,"last_original_map_norm":result["points"][completed]["original_map_norm"],
        "max_affine_drift":max_drift,"chart_calls":0,"world_steps":0}));
    normal_block::test_config(true);
}

fn bits(values: impl IntoIterator<Item=f64>) -> Vec<String> {
    values.into_iter().map(|x| format!("f64:{:016x}",x.to_bits())).collect()
}

pub(super) fn dump(robot: &Robot, stage: &str, bodies: &[Body], pile_rows: usize, residual: Option<f64>) {
    CONTEXT.with(|c| {
        let context=c.borrow();
        let Some((step,label))=context.as_ref() else { return; };
        let Some(dir)=std::env::var_os("LEGOPHYS_TARGET52_NUMERIC_DIR") else { return; };
        let rows: Vec<_> = robot.rows.iter().map(|r| serde_json::json!({
            "slot":r.slot,"approach_speed":bits([r.approach_speed]),"gap":bits([r.gap]),
            "normal":bits(r.normal.iter().copied()),"arm":bits(r.arm.iter().copied()),
            "jac":bits(r.jac.iter().copied()),"response":bits(r.response.iter().copied()),
            "angular":bits(r.angular.iter().copied()),"spin_response":bits(r.spin_response.iter().copied()),
            "k":bits(r.k.iter().copied()),"impulse":bits(r.impulse.iter().copied()),
            "torque":bits(r.torque.iter().copied())
        })).collect();
        let body_rows:Vec<_>=bodies.iter().map(|b|serde_json::json!({
            "velocity":bits(b.velocity.iter().copied()),"spin":bits(b.spin.iter().copied()),
            "inverse_mass":bits([b.inverse_mass]),"inverse_inertia":bits(b.inverse_inertia.iter().copied())
        })).collect();
        let packet=serde_json::json!({"schema":"legophys-target52-linearized-constraints-v1",
            "pick_step":step,"label":label,"stage":stage,"pile_rows":pile_rows,"rows":rows,
            "bodies":body_rows,"dq":bits(robot.dq.iter().copied()),"residual":residual,
            "matrix_storage":"column_major","units":"native reference mass, mm, s",
            "normal_block_enabled":normal_block::enabled(),"runtime_snapshot":false});
        let dir=std::path::Path::new(&dir);
        std::fs::create_dir_all(dir).unwrap();
        let path=dir.join(format!("{label}-{step}-{stage}.json"));
        std::fs::write(path,serde_json::to_string_pretty(&packet).unwrap()+"\n").unwrap();
    });
}
