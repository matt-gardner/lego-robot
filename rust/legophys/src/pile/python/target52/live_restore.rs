//! FUTURE IGNORED physical harness. CURRENT allocation is BUILD/PURE ONLY.
//! No invocation until a separately selected parent commission. No candidates.
use super::*;
use super::continuation_view::{Encoder,fingerprint};
use super::continuation_evidence::{Evidence,delta_size};
use super::continuation_control::{compare_then_record,guarded,terminal_phases,recover_cases,recovery_summary};
use serde::Serialize;
use serde_json::{json,Value};
use std::io;
use std::path::Path;
use arm::coupled::Robot;
fn err(s:&str)->io::Error{io::Error::new(io::ErrorKind::InvalidData,s)}
#[derive(Serialize)]
#[serde(rename="ObserverInspection")]
struct ObserverInspection<'a>{enabled:bool,instance_id:u64,epoch:u64,last:&'a Option<crate::impulse_ledger::Ledger>}
#[derive(Serialize)]
#[serde(rename="ContinuationObservations")]
pub(super) struct Observations<'a>{
    poses:Vec<[f64;7]>,velocities:Vec<[f64;6]>,arm_poses:Vec<[f64;7]>,arm_velocities:Vec<[f64;6]>,
    arm_contacts:Vec<(usize,usize,f64)>,pick_state:Option<(usize,f64)>,arm_depth:f64,
    settlement_report:Value,impulse_observer:ObserverInspection<'a>,current_capture_active:bool,test_flags:Value,
}
pub(super) fn observations(w:&World)->Observations<'_>{Observations{poses:w.poses(),velocities:w.velocities(),
    arm_poses:w.arm_poses(),arm_velocities:w.arm_velocities(),arm_contacts:w.arm_contacts(),pick_state:w.pick_state(),arm_depth:w.arm_depth(),
    settlement_report:prefix_identity::settlement_report(w),impulse_observer:ObserverInspection{enabled:w.impulse_observer.enabled,
        instance_id:w.impulse_observer.instance_id,epoch:w.impulse_observer.epoch,last:&w.impulse_observer.last},
    current_capture_active:crate::impulse_ledger::active(),test_flags:Robot::reliability_snapshot_inspection()}}
pub(super) fn off(){Robot::reliability_finite_configure(false);Robot::reliability_active_configure(false);Robot::reliability_angular(false);
    Robot::reliability_warm(false);Robot::reliability_block(false);Robot::reliability_context(None,"");AUDIT.with(|v|v.set(None));}
pub(super) fn protocol(w:&World,id:u64)->io::Result<()>{
    let flags=Robot::reliability_snapshot_inspection();
    if ["normal_block_enabled","projected_warm_flag","angular_block_enabled","old_active_chart_enabled","finite_stage_enabled"].iter().any(|k|flags[k]!=false)
        ||flags["normal_block_counts"]!=json!([0,0])||w.parts.len()!=0||w.settlement.enabled()
        ||w.impulse_observer.enabled||w.impulse_observer.last.is_some()||w.impulse_observer.instance_id!=id
        ||crate::impulse_ledger::active(){return Err(err("control/observation state outside frozen OFF protocol"));}
    if !w.poses().iter().flatten().chain(w.velocities().iter().flatten()).all(|v|v.is_finite())
        ||!w.robot.as_ref().is_some_and(|r|r.reliability_all_finite())||!w.arm_depth().is_finite()
        ||!w.pick_state().is_some_and(|(_,s)|s.is_finite()){return Err(err("nonfinite active original05 state"));}Ok(())
}
struct Case{label:&'static str,world:World,suffix_steps:usize,observer_id:u64,encoder:Encoder,last_native_attempt_panicked:bool}
#[derive(Default)]
struct Progress{cases:Vec<Case>,construction_attempted:bool,prefix_start_tick:Option<u64>,prefix_complete:bool,restore_attempts:usize,start_z:Option<f64>}
impl Case{
    fn new(label:&'static str,world:World,encoder:Encoder)->Self{let id=world.impulse_observer.instance_id;
        Self{label,world,suffix_steps:0,observer_id:id,encoder,last_native_attempt_panicked:false}}
    fn encode(&mut self)->io::Result<()>{protocol(&self.world,self.observer_id)?;
        self.encoder.encode(&self.world,&observations(&self.world)).map_err(|e|err(&e.to_string()))?;
        if self.encoder.observer_id!=Some(self.observer_id){return Err(err("scoped observer identity not captured exactly once"));}Ok(())}
    fn step(&mut self)->io::Result<()>{protocol(&self.world,self.observer_id)?;
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||self.world.step(1)));
        if result.is_err(){self.last_native_attempt_panicked=true;return Err(err("native original05 World.step panicked; partial actual state retained"));}
        self.suffix_steps+=1;self.encode()
    }
    fn record(&self)->Value{json!({"case":self.label,"suffix_steps_completed":self.suffix_steps,
        "pick_step_after":self.world.robot_step,"last_native_attempt_panicked":self.last_native_attempt_panicked,"tick":self.world.tick,"robot_step":self.world.robot_step,
        "observer_id_actual":self.observer_id,"view_bytes":self.encoder.bytes().len(),"order_bytes":self.encoder.order_bytes().len(),
        "world_f32_bits":self.encoder.stats.world_f32_bits,"world_f64_bits":self.encoder.stats.world_f64_bits,
        "world_maps":self.encoder.stats.world_maps,"allowed_maps":self.encoder.stats.allowed_maps,"max_context":self.encoder.stats.max_context,
        "comparison_fnv64_diagnostic_not_acceptance":format!("{:016x}",fingerprint(self.encoder.bytes())),
        "actual_order_fnv64_diagnostic_not_acceptance":format!("{:016x}",fingerprint(self.encoder.order_bytes()))})}
}
// Raw native bytes are NEVER read from any external file by this harness.
pub(super) fn capture(w:&World,label:&str,e:&mut Evidence,terminal:bool)->io::Result<Vec<u8>>{
    let expected=bincode::serialized_size(w).map_err(|x|err(&x.to_string()))?;
    if !e.budget.can_fit(expected,terminal){return Err(err("raw capture would exceed evidence budget"));}
    let before=bincode::serialize(w).map_err(|x|err(&x.to_string()))?;
    e.bytes(&format!("{label}-raw-before.bin"),&before,terminal)?;
    let graph=lossless_fields::capture(w).map_err(|x|err(&x.to_string()))?;
    e.json(&format!("{label}-fields.json"),&graph,terminal)?;drop(graph);
    let obs=observations(w);let graph=lossless_fields::capture(&obs).map_err(|x|err(&x.to_string()))?;
    e.json(&format!("{label}-observations.json"),&graph,terminal)?;drop(graph);drop(obs);
    let after=bincode::serialize(w).map_err(|x|err(&x.to_string()))?;
    e.bytes(&format!("{label}-raw-after.bin"),&after,terminal)?;
    e.json(&format!("{label}-metadata.json"),&json!({"case_label":label,"tick":w.tick,"robot_step":w.robot_step,
        "snapshot_bytes":before.len(),"readonly_capture_guard":before==after,"parts_len":w.parts.len(),
        "same_build_only":true,"snapshot_source":"actual current World, never injected/root/frozenpacket",
        "opaque_private_process_and_unserialized_state":"UNRESOLVED"}),terminal)?;
    if before!=after{return Err(err("readonly initial/terminal inspection changed native bytes"));}Ok(before)
}
fn public_record(c:&Case,e:&mut Evidence)->io::Result<()>{
    let mut header=Vec::new();header.extend_from_slice(&(c.suffix_steps as u64).to_le_bytes());
    header.extend_from_slice(&c.world.tick.to_le_bytes());header.extend_from_slice(&(c.world.robot_step as u64).to_le_bytes());
    header.extend_from_slice(&c.observer_id.to_le_bytes());header.extend_from_slice(&(c.encoder.observations().len()as u64).to_le_bytes());
    e.append_parts(&format!("{}-public-observations.rawbits",c.label),&[&header,c.encoder.observations()])
}
fn terminal_case(c:&mut Case,e:&mut Evidence,reason:&Value)->Value{
    // These are read-only attempts, including on lagging controls. Never step.
    let label=format!("terminal-{}-suffix{}",c.label,c.suffix_steps);
    let (encode_error,captured)=terminal_phases(&mut (&mut *c,&mut *e),|(c,_)|c.encode(),
        |(c,e)|capture(&c.world,&label,e,true).map(|_|()));
    let capture_error=captured.err();
    let view_error=guarded(||{if encode_error.is_some(){return Err(err("view not emitted: encoder did not capture actual current state"));}
        e.bytes(&format!("{label}.view"),c.encoder.bytes(),true)}).err();
    let order_error=guarded(||{if encode_error.is_some(){return Err(err("order not emitted: encoder did not capture actual current state"));}
        e.bytes(&format!("{label}.order"),c.encoder.order_bytes(),true)}).err();
    let (record,record_error)=match guarded(||Ok(c.record())){Ok(v)=>(v,None),Err(f)=>(json!({"case":c.label,"suffix_steps_completed":c.suffix_steps}),Some(f))};
    json!({"record":record,"record_error":record_error,"encode_error":encode_error,"capture_error":capture_error,
        "view_error":view_error,"order_error":order_error,"terminal_and_first_divergence_same_saved_state":reason["kind"]!="COMPLETED"})
}
fn terminal(cases:&mut[Case],e:&mut Evidence,reason:&Value)->Vec<Value>{
    // Shared opaque-callback recovery helper catches whole-case unwinds and
    // continues later cases; no retries of a failed case/phase or native step.
    let results=recover_cases(cases,|c|Ok(terminal_case(c,e,reason)));
    results.into_iter().zip(cases.iter()).map(|(result,c)|match result{
        Ok(v)=>v,Err(f)=>json!({"case":c.label,"suffix_steps_completed":c.suffix_steps,"terminal_case_error":f})}).collect()
}
fn routine_round(cases:&[Case],round:usize,e:&mut Evidence)->io::Result<()>{
    let line=serde_json::to_vec(&json!({"round":round,"exact_comparisons_passed":true,
        "cases":cases.iter().map(|c|c.record()).collect::<Vec<_>>(),"digest_is_not_acceptance":true})).map_err(|x|err(&x.to_string()))?;
    let mut size=delta_size(cases[0].encoder.previous_bytes(),cases[0].encoder.bytes())?;
    for c in cases{size=size.checked_add(delta_size(c.encoder.previous_order(),c.encoder.order_bytes())?).ok_or_else(||err("round size overflow"))?;}
    size=size.checked_add(line.len()as u64+1).ok_or_else(||err("round size overflow"))?;
    if !e.budget.can_fit(size,false){return Err(err("complete round evidence would consume terminal reserve"));}
    e.delta("common-full-physics-view.delta",cases[0].encoder.previous_bytes(),cases[0].encoder.bytes())?;
    for c in cases{e.delta(&format!("{}-actual-map-order.delta",c.label),c.encoder.previous_order(),c.encoder.order_bytes())?;}
    e.append_parts("comparisons.jsonl",&[&line,b"\n"])
}
fn run(e:&mut Evidence,p:&mut Progress)->io::Result<Value>{
    // Allocate all bounded comparison arenas BEFORE any World construction.
    let mut encoders=(0..3).map(|_|Encoder::new().map_err(|x|err(&x.to_string()))).collect::<io::Result<Vec<_>>>()?.into_iter();
    off();p.construction_attempted=true;let (original,initial_error)=initial_world();p.start_z=Some(original.poses()[51][2]);
    p.prefix_start_tick=Some(original.tick);p.cases.push(Case::new("O",original,encoders.next().unwrap()));
    p.cases[0].world.step(1280);p.prefix_complete=true;let prefix_tick=p.cases[0].world.tick;
    let original_bytes=capture(&p.cases[0].world,"initial-O",e,false)?; // BEFORE first restore.
    p.restore_attempts+=1;let first_a:World=bincode::deserialize(&original_bytes).map_err(|x|err(&x.to_string()))?;
    p.cases.push(Case::new("A",first_a,encoders.next().unwrap()));let a_bytes=capture(&p.cases[1].world,"initial-A",e,false)?;
    p.restore_attempts+=1;let first_b:World=bincode::deserialize(&original_bytes).map_err(|x|err(&x.to_string()))?;
    p.cases.push(Case::new("B",first_b,encoders.next().unwrap()));let b_bytes=capture(&p.cases[2].world,"initial-B",e,false)?;
    let start_z=p.start_z.unwrap();let cases=&mut p.cases;
    let mut reason=json!({"kind":"COMPLETED"});let mut mismatch=false;let mut completed=0usize;
    let mut telemetry_errors=Vec::new();
    // Initial boundaries use the same compare-before-IO policy. Construction,
    // raw captures and the two once-only restores above remain unchanged.
    for i in 0..cases.len(){
        if let Err(error)=cases[i].encode(){reason=json!({"kind":"INITIAL_CONTROL_RESOURCE_OR_PROTOCOL_ERROR","case":cases[i].label,"error":error.to_string()});break;}
        let inspected=compare_then_record(if i==0{None}else{Some(cases[0].encoder.bytes())},cases[i].encoder.bytes(),||public_record(&cases[i],e));
        let stop=inspected.stop();
        if let Some(offset)=inspected.difference{reason=json!({"kind":"INITIAL_CAPTURED_PHYSICS_DIFFERENCE","case":cases[i].label,"first_typed_byte_offset":offset});mismatch=true;}
        if let Some(failure)=inspected.telemetry_failure{
            telemetry_errors.push(json!({"case":cases[i].label,"boundary":"INITIAL","failure":failure}));
            if !mismatch{reason=json!({"kind":"EVIDENCE_RESOURCE_OR_IO_ERROR","case":cases[i].label,"boundary":"INITIAL"});}
        }
        if stop{break;}
    }
    if reason["kind"]=="COMPLETED"&&a_bytes!=b_bytes{reason=json!({"kind":"INITIAL_A_B_RAW_MISMATCH","no_recloning":true});}
    if reason["kind"]=="COMPLETED"{
        routine_round(cases,0,e)?;for c in cases.iter_mut(){c.encoder.commit();}
        'rounds:for round in 1..=3720{
            for i in 0..3{
                if let Err(error)=cases[i].step(){reason=json!({"kind":"CONTROL_RESOURCE_OR_PROTOCOL_ERROR","case":cases[i].label,"round":round,"error":error.to_string()});break 'rounds;}
                let inspected=compare_then_record(if i==0{None}else{Some(cases[0].encoder.bytes())},cases[i].encoder.bytes(),||public_record(&cases[i],e));
                let stop=inspected.stop();
                if let Some(offset)=inspected.difference{
                    reason=json!({"kind":"CAPTURED_PHYSICS_EVOLUTION_DIFFERENCE","case":cases[i].label,"round":round,
                        "first_typed_byte_offset":offset,"other_controls_not_advanced_to_align":true});mismatch=true;
                }
                if let Some(failure)=inspected.telemetry_failure{
                    telemetry_errors.push(json!({"case":cases[i].label,"round":round,"failure":failure}));
                    if !mismatch{reason=json!({"kind":"EVIDENCE_RESOURCE_OR_IO_ERROR","case":cases[i].label,"round":round});}
                }
                if stop{break 'rounds;}
            }
            if let Err(error)=routine_round(cases,round,e){reason=json!({"kind":"EVIDENCE_RESOURCE_OR_IO_ERROR","round":round,"error":error.to_string()});break;}
            completed=round;for c in cases.iter_mut(){c.encoder.commit();}
        }
    }
    let initial_ab_raw_equal=a_bytes==b_bytes;
    let controls=cases.iter().map(|c|{
        let lift=c.world.poses()[51][2]-start_z;let slip=c.world.pick_state().unwrap().1;let depth=c.world.arm_depth();
        json!({"case":c.label,"suffix_steps":c.suffix_steps,"tick":c.world.tick,"robot_step":c.world.robot_step,
            "lift_m":lift,"slip_m":slip,"arm_peak_depth_m":depth,
            "physical_gates_passed":lift>=0.060&&slip<0.0001&&depth<0.00005,
            "original05_expected_slip_exact":slip.to_bits()==0.00024635767404602494f64.to_bits()})
    }).collect::<Vec<_>>();
    let complete=completed==3720&&reason["kind"]=="COMPLETED";
    let reproduced=complete&&controls.iter().all(|v|v["original05_expected_slip_exact"]==true);
    Ok(json!({"schema":"original05-live-first-restore-control-result-v2","reason":reason,"independent_telemetry_errors":telemetry_errors,
        "initial_A_B_raw_equal":initial_ab_raw_equal,"initial_prefix_tick":prefix_tick,"prefix_ticks":1280,"prefix_count":1,
        "continuation_rounds_recorded":completed,"actual_continuation_steps":cases.iter().map(|c|c.suffix_steps).sum::<usize>(),
        "actual_total_world_ticks":1280+cases.iter().map(|c|c.suffix_steps).sum::<usize>(),
        "staggered_actual_offsets":controls,
        "captured_evolution_H_falsified":mismatch,"captured_evolution_H_held_for_full_population":complete&&!mismatch,
        "original05_control_reproduced":reproduced,
        "max_initial_arm_error":initial_error,"reserved_evidence_bytes_before_terminal":e.budget.used,"evidence_cap":e.budget.cap,
        "opaque_private_unserialized_and_intrasweep_state":"UNRESOLVED_NOT_AN_EQUIVALENCE_CLAIM",
        "old_fivepath_RED_three_BLOCKED_preserved":true,"old_clone_gate_waived":false,
        "finite_factory_candidate_count":0,"runtime_adopted":false,"force_calibrated":false}))
}
#[test]
#[ignore="UNCOMMISSIONED physical experiment; current allocation BUILD/PURE ONLY"]
fn original05_live_first_restore_controls(){
    let folder=std::env::var("LEGOPHYS_LIVE_RESTORE_OUTPUT").expect("new output path only after separate parent commission");
    let source=std::env::var("LEGOPHYS_LIVE_RESTORE_SOURCE").unwrap();let binary=std::env::var("LEGOPHYS_LIVE_RESTORE_BINARY_SHA256").unwrap();
    let robot_path=std::env::var("LEGOPHYS_TARGET52_ROBOT").expect("pinned original XML and sibling assets, parent pre/post SHA checks");
    let robot_bytes=std::fs::read(&robot_path).unwrap();
    let fixture=include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/fixtures/target52-cold-initial.json"));
    let mut e=Evidence::new(Path::new(&folder)).unwrap();
    e.bytes("input-so101.xml",&robot_bytes,false).unwrap();e.bytes("input-target52-cold-initial.json",fixture,false).unwrap();
    e.json("input-provenance.json",&json!({"robot_xml_path":robot_path,"robot_xml_bytes":robot_bytes.len(),
        "robot_xml_fnv64_diagnostic":format!("{:016x}",fingerprint(&robot_bytes)),"expected_robot_sha256_from_protocol":"982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805",
        "fixture_bytes":fixture.len(),"fixture_fnv64_diagnostic":format!("{:016x}",fingerprint(fixture)),
        "copied_inputs_are_provenance_not_snapshot_or_state_injection":true,"actual_SHA_and_sibling_assets_require_parent_pre_post_validation":true}),false).unwrap();
    e.json("invocation.json",&json!({"schema":"original05-live-first-restore-invocation-v1",
        "plan":"ORIGINAL05_LIVE_RESTORE_CONTROL_PLAN.md@13fb535","implementation":source,"test_binary_sha256":binary,
        "prospective_world_ticks":12440,"planned_prefix_count":1,"planned_first_restores":2,
        "finite_or_cold_paths":0,"this_code_or_environment_is_not_itself_a_commission":true}),false).unwrap();
    let mut progress=Progress::default();
    let caught=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||run(&mut e,&mut progress)));
    let mut result=match caught{Ok(Ok(v))=>v,Ok(Err(error))=>json!({"status":"INCOMPLETE_RESOURCE_CAPTURE_OR_PROTOCOL","error":error.to_string(),"no_replacement_prefix":true}),
        Err(_)=>json!({"status":"INCOMPLETE_NATIVE_OR_CAPTURE_PANIC","no_replacement_prefix":true})};
    let reason=result.get("reason").cloned().unwrap_or_else(||json!({"kind":"INCOMPLETE"}));
    // A small best-effort summary is attempted BEFORE risky terminal work.
    // Existing mismatch and run/telemetry errors are copied, never replaced by
    // later recovery failures. All writes still share the unchanged 8GiB cap.
    let recovery_core=recovery_summary(&result,progress.cases.iter().map(|c|json!({"case":c.label,"suffix_steps_completed":c.suffix_steps,
        "tick":c.world.tick,"robot_step":c.world.robot_step,"partial_native_tick_possible":c.last_native_attempt_panicked})).collect());
    let emergency_summary_error=guarded(||e.final_json("run-emergency-summary.json",&recovery_core)).err();
    let (terminal_records,terminal_recovery_error)=match guarded(||Ok(terminal(&mut progress.cases,&mut e,&reason))){
        Ok(v)=>(v,None),Err(f)=>(Vec::new(),Some(f))};
    let complete_capture=progress.cases.len()==3&&terminal_records.len()==3&&terminal_recovery_error.is_none()
        &&terminal_records.iter().all(|v|v.get("record").is_some()&&["terminal_case_error","record_error","encode_error","capture_error","view_error","order_error"].iter().all(|k|v[*k].is_null()));
    let prefix_ticks=if progress.prefix_complete{1280}else{progress.cases.first().zip(progress.prefix_start_tick).map_or(0,|(c,start)|c.world.tick.saturating_sub(start).min(1280)as usize)};
    result["progress_even_on_early_error"]=json!({"construction_attempted":progress.construction_attempted,
        "prefix_complete":progress.prefix_complete,"actual_completed_prefix_ticks":prefix_ticks,"restore_attempts":progress.restore_attempts,
        "constructed_cases":progress.cases.iter().map(|c|match guarded(||Ok(c.record())){Ok(v)=>v,Err(f)=>json!({"case":c.label,"suffix_steps_completed":c.suffix_steps,"record_error":f})}).collect::<Vec<_>>(),
        "completed_total_world_ticks":prefix_ticks+progress.cases.iter().map(|c|c.suffix_steps).sum::<usize>(),
        "partial_native_tick_possible":!progress.prefix_complete||progress.cases.iter().any(|c|c.last_native_attempt_panicked)});
    result["terminal_and_first_divergence_records"]=json!(terminal_records);result["capture_complete"]=json!(complete_capture);
    result["terminal_recovery_error"]=json!(terminal_recovery_error);result["emergency_summary_error"]=json!(emergency_summary_error);
    result["reserved_evidence_bytes_after_captures"]=json!(e.budget.used);
    if !complete_capture||emergency_summary_error.is_some(){result["captured_evolution_H_held_for_full_population"]=json!(false);}
    let final_result_error=guarded(||e.final_json("result.json",&result)).err();
    if final_result_error.is_some(){
        result["captured_evolution_H_held_for_full_population"]=json!(false);
        let fallback=json!({"prior_run_summary":recovery_core,"terminal_capture_complete":complete_capture,
            "terminal_recovery_error":result["terminal_recovery_error"],"emergency_summary_error":result["emergency_summary_error"],
            "final_result_error":final_result_error,"captured_evolution_H_held_for_full_population":false});
        let fallback_error=guarded(||e.final_json("emergency-result.json",&fallback)).err();
        eprintln!("ORIGINAL05_RECOVERY final_error={final_result_error:?} fallback_error={fallback_error:?}");
    }
    println!("ORIGINAL05_LIVE_RESTORE {result}");
    assert!(final_result_error.is_none()&&result["captured_evolution_H_held_for_full_population"]==true&&result["original05_control_reproduced"]==true,
        "identity/control H failed or incomplete; retain all evidence, no rerun");
}
