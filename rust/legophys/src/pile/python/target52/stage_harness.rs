//! FUTURE ignored native test. BUILD/PURE ONLY until separate commission.
use super::*;
use super::stage_accounting::{self as stage,Recorder,Baseline,Event,BOUNDARY_ROUTINE,STAGE_LIMIT,EVENT_CAP};
use super::continuation_view::Encoder;
use super::continuation_evidence::{Evidence,TERMINAL_RESERVE};
use super::continuation_control::{guarded,compare_then_record};
use serde_json::{json,Value};
use std::{io,path::Path};
fn error(s:&str)->io::Error{io::Error::other(s)}
#[derive(Default)]
struct Progress{world:Option<World>,construction_attempted:bool,start_tick:Option<u64>,prefix_complete:bool,
    suffix_completed:usize,native_attempt_inflight:bool,observer_id:Option<u64>,mismatch:Option<Value>,errors:Vec<Value>,boundaries:usize}
fn boundary(p:&mut Progress,index:usize,encoder:&mut Encoder,baseline:&mut Baseline,e:&mut Evidence)->io::Result<()>{
    let w=p.world.as_ref().unwrap();let id=p.observer_id.unwrap();live_restore::protocol(w,id)?;
    encoder.encode(w,&live_restore::observations(w)).map_err(|_|error("strict boundary encoder failure"))?;
    if encoder.observer_id!=Some(id){return Err(error("scoped observer ID not captured"));}
    let expected=baseline.next()?;
    let inspected=compare_then_record(Some(expected),encoder.bytes(),||{
        e.bytes(&format!("expected-boundary{index}.view"),expected,false)?;
        e.bytes(&format!("actual-boundary{index}.view"),encoder.bytes(),false)?;
        e.bytes(&format!("actual-boundary{index}.order"),encoder.order_bytes(),false)?;
        live_restore::capture(w,&format!("boundary{index}-O"),e,false)?;Ok(())
    });
    let stop=inspected.stop();
    if let Some(offset)=inspected.difference{p.mismatch=Some(json!({"boundary":index,"first_exact_typed_byte_difference":offset}));}
    if let Some(f)=inspected.telemetry_failure{p.errors.push(json!({"boundary":index,"capture_error":f}));}
    if stop{return Err(error("boundary mismatch or independent evidence failure; no next step"));}
    p.boundaries+=1;Ok(())
}
#[test]
#[ignore="UNCOMMISSIONED stage accounting physical diagnostic; BUILD/PURE ONLY"]
fn original05_passive_stage_accounting_once(){
    let folder=std::env::var("LEGOPHYS_STAGE_OUTPUT").expect("new path only after separate physical commission");
    let source=std::env::var("LEGOPHYS_STAGE_SOURCE").unwrap();let binary=std::env::var("LEGOPHYS_STAGE_BINARY_SHA256").unwrap();
    let baseline_path=std::env::var("LEGOPHYS_STAGE_BASELINE_VIEW_DELTA").expect("ordinary physical001 common-view delta, NEVER a native snapshot");
    assert!(Path::new(&baseline_path).extension().is_some_and(|s|s=="delta"));
    let robot_path=std::env::var("LEGOPHYS_TARGET52_ROBOT").unwrap();
    let mut e=Evidence::new(Path::new(&folder)).unwrap();
    // Shared 8GiB total, not separate independent 8GiB writers.
    e.budget.cap=BOUNDARY_ROUTINE+TERMINAL_RESERVE;
    let stage_file=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&folder).join("stage-events.typed")).unwrap();
    let recorder=Recorder::new(Box::new(stage_file),STAGE_LIMIT,EVENT_CAP).unwrap();
    let mut encoder=Encoder::new().unwrap();
    let mut baseline=Baseline::new(std::fs::File::open(&baseline_path).unwrap());
    // All bounded recorder/comparison/replay arenas exist BEFORE World creation.
    e.bytes("input-so101.xml",&std::fs::read(&robot_path).unwrap(),false).unwrap();
    e.bytes("input-fixture.json",include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/fixtures/target52-cold-initial.json")),false).unwrap();
    e.json("invocation.json",&json!({"schema":"original05-passive-stage-invocation-v1","source":source,"binary_sha256":binary,
        "frozen_plan":"d05041aa5ad3e62aa23c96284d58646ba575876c","baseline_ordinary_delta":baseline_path,
        "robot_xml_path":robot_path,"all_actual_input_asset_SHA_pins_require_parent_pre_post_validation":true,
        "maximum_World_ticks":1282,"restores":0,"impulse_observer_enabled":false,
        "total_budget":super::continuation_evidence::TOTAL,"stage_routine_cap":STAGE_LIMIT,
        "boundary_routine_cap":BOUNDARY_ROUTINE,"terminal_reserve":TERMINAL_RESERVE,
        "summary_inside_terminal":super::continuation_evidence::SUMMARY_RESERVE,
        "environment_and_source_are_not_commission":true}),false).unwrap();
    stage::install(recorder).unwrap();let mut p=Progress::default();
    let run=guarded(||{
        live_restore::off();p.construction_attempted=true;
        let (w,_)=initial_world();p.observer_id=Some(w.impulse_observer.instance_id);p.start_tick=Some(w.tick);p.world=Some(w);
        p.native_attempt_inflight=true;p.world.as_mut().unwrap().step(1280);p.native_attempt_inflight=false;p.prefix_complete=true;
        boundary(&mut p,0,&mut encoder,&mut baseline,&mut e)?;
        for suffix in 0..2{
            stage::open_tick(1280+suffix).map_err(|_|error("recorder tick protocol"))?;
            let w=p.world.as_ref().unwrap();stage::record(Event::TickBegin,||(w.tick,w.robot_step));
            live_restore::protocol(w,p.observer_id.unwrap())?;
            p.native_attempt_inflight=true;p.world.as_mut().unwrap().step(1);p.native_attempt_inflight=false;p.suffix_completed+=1;
            let w=p.world.as_ref().unwrap();stage::record(Event::TickEnd,||(w.tick,w.robot_step));
            boundary(&mut p,suffix+1,&mut encoder,&mut baseline,&mut e)?;
        }Ok(())
    });
    let recorder=stage::take().unwrap();let status=recorder.status();drop(recorder);
    let run_error=run.err();
    let prefix_ticks=if p.prefix_complete{1280}else{p.world.as_ref().zip(p.start_tick).map_or(0,|(w,start)|w.tick.saturating_sub(start).min(1280)as usize)};
    let core=json!({"schema":"original05-passive-stage-result-v1","source":source,"binary_sha256":binary,
        "run_error":run_error,"control_mismatch":p.mismatch,"independent_boundary_errors":p.errors,
        "recorder":status,"prefix_complete":p.prefix_complete,"actual_prefix_ticks":prefix_ticks,"completed_suffix_ticks":p.suffix_completed,
        "actual_completed_World_ticks":prefix_ticks+p.suffix_completed,"partial_native_tick_possible":p.native_attempt_inflight,
        "successful_boundaries":p.boundaries,"construction_attempted":p.construction_attempted,
        "World_deserializations":0,"native_snapshot_input":false,"observer_enabled":false,
        "no_universal_abort_OOM_kill_or_IO_atomicity_claim":true,"original_task_slip_RED_not_regraded":true,
        "accounting_complete_means_event_control_and_capture_coverage_not_physical_law_validation":true,
        "numerical_stage_delta_closure_requires_readonly_analysis_of_actual_capture":true});
    let emergency_error=guarded(||e.final_json("run-emergency-summary.json",&core)).err();
    // Terminal failures never overwrite a prior mismatch/error. Ordinary unwind
    // is caught per attempt; raw capture still attempted after encode failure.
    let mut terminal_errors=Vec::new();
    if let Some(w)=&p.world{
        if let Err(f)=guarded(||encoder.encode(w,&live_restore::observations(w)).map_err(|_|error("terminal encoder"))){terminal_errors.push(json!({"encode":f}));}
        else{
            if let Err(f)=guarded(||e.bytes("terminal.view",encoder.bytes(),true)){terminal_errors.push(json!({"view":f}));}
            if let Err(f)=guarded(||e.bytes("terminal.order",encoder.order_bytes(),true)){terminal_errors.push(json!({"order":f}));}
        }
        if let Err(f)=guarded(||live_restore::capture(w,"terminal-O",&mut e,true).map(|_|())){terminal_errors.push(json!({"raw_and_graph_capture":f}));}
    }else{terminal_errors.push(json!({"no_constructed_World":true}));}
    let complete=status.accounting_complete&&run_error.is_none()&&p.mismatch.is_none()&&p.errors.is_empty()
        &&p.prefix_complete&&p.suffix_completed==2&&p.boundaries==3&&!p.native_attempt_inflight
        &&terminal_errors.is_empty()&&emergency_error.is_none();
    let mut result=core;result["accounting_complete"]=json!(complete);result["terminal_errors"]=json!(terminal_errors);
    result["emergency_summary_error"]=json!(emergency_error);result["boundary_reserved_bytes"]=json!(e.budget.used);
    let finalized=stage::finalize_result(&mut result,|name,value|e.final_json(name,value));
    if finalized.final_error.is_some(){eprintln!("PASSIVE_STAGE_FINAL_WRITE {:?}; fallback {:?}",finalized.final_error,finalized.fallback_error);}
    println!("ORIGINAL05_PASSIVE_STAGE {result}");
    assert!(complete&&finalized.final_error.is_none(),"incomplete/falsified stage accounting; preserve partials, no retry");
}
