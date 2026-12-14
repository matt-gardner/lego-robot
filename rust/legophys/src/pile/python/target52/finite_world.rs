//! EXACT five physical paths; this harness never injects row packets/root forces.
use super::*;
use serde_json::{json,Value};
use std::path::Path;
use std::io::Write;
use arm::coupled::Robot;

fn write_new(path:&Path,value:&Value){
    let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();
    f.write_all((serde_json::to_string(value).unwrap()+"\n").as_bytes()).unwrap();
}
fn configure(block:bool,finite:bool){
    Robot::reliability_active_configure(false);Robot::reliability_angular(false);Robot::reliability_warm(false);
    Robot::reliability_block(block);Robot::reliability_finite_configure(finite);
    Robot::reliability_context(None,"");AUDIT.with(|v|v.set(None));
}
fn all_finite(w:&World)->bool{
    w.poses().iter().flatten().chain(w.velocities().iter().flatten()).all(|v|v.is_finite())
        &&w.arm_poses().iter().flatten().chain(w.arm_velocities().iter().flatten()).all(|v|v.is_finite())
        &&w.bodies.iter().all(|b|b.inverse_mass.is_finite()&&b.inverse_inertia.iter().all(|v|v.is_finite()))
        &&w.robot.as_ref().is_some_and(|r|r.reliability_all_finite())
        &&w.pick_state().is_some_and(|(_,s)|s.is_finite())&&w.arm_depth().is_finite()
}
fn blocked(label:&str,reason:&str)->Value{json!({"label":label,"completed":false,"blocked_or_panicked":reason,
    "physical_gates_passed":false,"control_comparison_passed":false,"candidate_qualified":false})}

fn run_path(mut w:World,start_z:f64,offset:usize,ticks:usize,label:&str,block:bool,finite:bool,out:&Path)->Value{
    configure(block,finite);
    let mut trace=Vec::new();let mut first_slip=None;let mut first_nonfinite=None;
    let mut peak_depth=w.arm_depth();let mut peak_slip=w.pick_state().unwrap().1;
    let mut panic_step=None;let mut completed=0usize;
    for i in 0..ticks {
        let step=offset+i;
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||w.step(1)));
        if result.is_err(){panic_step=Some(step);break;}
        completed+=1;
        let good=all_finite(&w);let slip=w.pick_state().unwrap().1;let depth=w.arm_depth();
        if slip>=0.0001&&first_slip.is_none(){first_slip=Some(step);}
        if !good&&first_nonfinite.is_none(){first_nonfinite=Some(step);}
        peak_depth=peak_depth.max(depth);peak_slip=peak_slip.max(slip);
        trace.push(json!({"pick_step":step,"tick_after":w.tick,"target_pose_m_wxyz":w.poses()[51],
            "target_velocity_m_s_rad_s":w.velocities()[51],"slip_m":slip,"arm_peak_depth_m":depth,
            "all_state_finite":good,"finite_local_stage_count_after_tick":Robot::reliability_finite_event_count()}));
        if !good{break;}
    }
    let lift=w.poses()[51][2]-start_z;let slip=w.pick_state().unwrap().1;let depth=w.arm_depth();
    let finished=completed==ticks&&panic_step.is_none();let safe=first_nonfinite.is_none()&&all_finite(&w);
    let physical=finished&&safe&&lift>=0.060&&peak_slip<0.0001&&peak_depth<0.00005;
    let counts=Robot::reliability_block(block);
    let mut stats=Robot::reliability_finite_stats();let events=stats.as_object_mut().unwrap().remove("events").unwrap();
    let numerical=stats["qualification_checks_passed"]==true&&stats["all_restorations_bit_exact"]==true;
    let expected=match label{
        "cold06_control"=>json!({"lift_m":0.06493276665643086,"slip_m":0.000012698547418677172,"arm_peak_depth_m":0.00002960927039384842}),
        "reached05_control"=>json!({"slip_m":0.00024635767404602494}),
        "reached06_control"=>json!({"lift_m":0.06505097506805571,"slip_m":0.000132120440875814,"arm_peak_depth_m":0.00002960927039384842}),
        _=>Value::Null,
    };
    let actual=json!({"lift_m":lift,"slip_m":slip,"arm_peak_depth_m":depth});
    let comparison=expected.as_object().is_none_or(|v|v.iter().all(|(k,x)|actual[k].as_f64().unwrap().to_bits()==x.as_f64().unwrap().to_bits()));
    let result=json!({"label":label,"completed":finished,"ticks_completed":completed,"ticks_expected":ticks,
        "pick_step_offset":offset,"normal_block_enabled":block,"finite_stage_enabled":finite,
        "target":52,"initial_cache":"cold public fixture; reached suffixes share ONE same-native prefix",
        "lift_m":lift,"slip_m":slip,"arm_peak_depth_m":depth,"observed_peak_slip_m":peak_slip,
        "observed_peak_arm_depth_m":peak_depth,"first_slip_gate_failure_pick_step":first_slip,
        "first_nonfinite_pick_step":first_nonfinite,"panic_pick_step":panic_step,"all_state_finite":safe,
        "physical_gates_passed":physical,"control_comparison_passed":comparison,"expected_control":expected,
        "finite_numerical_transaction_work_passed":numerical,"candidate_qualified":physical&&numerical,
        "normal_block_attempted_accepted":counts,"finite_stage_summary":stats,
        "old_active_chart_stats":Robot::reliability_active_stats(),
        "gate":{"min_lift_m":0.060,"max_slip_m":0.0001,"max_arm_depth_m":0.00005},
        "world_input_packet_or_root_injection":false,"runtime_adopted":false});
    write_new(&out.join(format!("{label}-ticks.json")),&json!({"label":label,"trace":trace}));
    write_new(&out.join(format!("{label}-local-stages.json")),&json!({"label":label,"summary":stats,"events":events}));
    println!("ORIGINAL52_FINITE_PATH {result}");
    result
}
fn guarded(w:World,z:f64,offset:usize,ticks:usize,label:&str,block:bool,finite:bool,out:&Path)->Value{
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||run_path(w,z,offset,ticks,label,block,finite,out)))
        .unwrap_or_else(|_|blocked(label,"path harness panicked; original stdout/stderr retained"));
    write_new(&out.join(format!("{label}-outcome.json")),&result);result
}

#[test]
#[ignore="FrozenONEfivepath original52 producing-stage regression; no runtime adoption"]
fn target52_finite_world_five_paths(){
    let output=std::env::var("LEGOPHYS_FINITE_WORLD_OUTPUT").unwrap();let out=Path::new(&output);
    std::fs::create_dir(out).expect("new immutable frozen physical output directory");
    write_new(&out.join("invocation.json"),&json!({"schema":"original52-fivepath-invocation-v1",
        "plan":"ORIGINAL52_FINITE_INTEGRATION_PLAN.md@5095217","base":"afeddb4553918759511254afd6a95f3cd5e92386",
        "implementation":std::env::var("LEGOPHYS_FINITE_SOURCE").unwrap(),
        "test_binary_sha256":std::env::var("LEGOPHYS_FINITE_BINARY_SHA256").unwrap(),
        "world_input_packets":false,"prefix_count":1,"expected_total_ticks":22440,"paths":5}));
    let mut results=Vec::new();
    for (label,finite) in [("cold06_control",false),("cold06_candidate",true)]{
        configure(true,false);
        let initial=std::panic::catch_unwind(initial_world);
        let result=match initial{
            Ok((w,_))=>{let z=w.poses()[51][2];guarded(w,z,0,5000,label,true,finite,out)},
            Err(_)=>{let r=blocked(label,"initial fixture construction failed");write_new(&out.join(format!("{label}-outcome.json")),&r);r}
        };results.push(result);
    }
    configure(false,false);
    let prefix=std::panic::catch_unwind(||{
        let (mut original,error)=initial_world();let z=original.poses()[51][2];original.step(1280);
        let finite=all_finite(&original);let snapshot=bincode::serialize(&original).unwrap();
        let clones:Vec<World>=(0..3).map(|_|bincode::deserialize(&snapshot).unwrap()).collect();
        let exact=clones.iter().all(|w|bincode::serialize(w).unwrap()==snapshot);
        write_new(&out.join("same-native-prefix.json"),&json!({"prefix_ticks":1280,"clones":3,"snapshot_bytes":snapshot.len(),
            "all_three_clones_byte_exact":exact,"all_state_finite":finite,"max_initial_arm_error":error,
            "prefix_slip_m":original.pick_state().unwrap().1,"prefix_target_pose":original.poses()[51],
            "external_snapshot_input":false,"snapshot_persisted":false,"same_test_binary_only":true}));
        assert!(exact&&finite);(clones,z)
    });
    let specs=[("reached05_control",false,false),("reached06_control",true,false),("reached06_candidate",true,true)];
    match prefix{
        Ok((clones,z))=>for (w,(label,block,finite)) in clones.into_iter().zip(specs){
            results.push(guarded(w,z,1280,3720,label,block,finite,out));
        },
        Err(_)=>for (label,_,_) in specs{
            let r=blocked(label,"ONE frozen prefix failed; no replacement prefix");
            write_new(&out.join(format!("{label}-outcome.json")),&r);results.push(r);
        }
    }
    configure(true,false);
    let controls=results.iter().filter(|r|r["label"].as_str().unwrap().ends_with("control"))
        .all(|r|r["completed"]==true&&r["control_comparison_passed"]==true&&r["all_state_finite"]==true);
    let candidates=results.iter().filter(|r|r["label"].as_str().unwrap().ends_with("candidate"))
        .all(|r|r["candidate_qualified"]==true);
    let qualified=results.len()==5&&controls&&candidates;
    let summary=json!({"schema":"original52-fivepath-physical-qualification-v1","paths":results,
        "all_five_outcomes_retained":true,"control_comparisons_passed":controls,
        "both_candidates_qualified":candidates,"qualified":qualified,"aggregate_status":if qualified{"PASS_TEST_ONLY"}else{"RED"},
        "normal_block_ceiling_unchanged":24,"local_ceiling_unchanged":256,
        "runtime_adopted":false,"new_wheel":false,"force_calibrated":false});
    write_new(&out.join("qualification.json"),&summary);println!("ORIGINAL52_FINITE_FIVE_PATHS {summary}");
    assert!(qualified,"frozenfivepath producing-layer integration physical/control/numeric gates failed; all outcomes retained");
}
