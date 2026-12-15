//! PURE opaque vectors/bytes/callbacks. No native World type/use or physics call.
use super::stage_accounting::{self as stage,Event as E,Machine,Recorder,Baseline};
use serde::Serialize;
use serde_json::json;
use std::{cell::{Cell,RefCell},rc::Rc,io::{self,Write},path::Path};
fn artifact(name:&str,v:&serde_json::Value){if let Some(root)=std::env::var_os("LEGOPHYS_STAGE_PURE_OUTPUT"){
    let f=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&root).join(name)).unwrap();serde_json::to_writer_pretty(f,v).unwrap();}}
fn bytes(name:&str,v:&[u8]){if let Some(root)=std::env::var_os("LEGOPHYS_STAGE_PURE_OUTPUT"){
    let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&root).join(name)).unwrap();f.write_all(v).unwrap();}}
fn solve(arm:bool,local:bool,warm_start:bool)->Vec<E>{let mut v=vec![E::SolveBegin{limit:if local{256}else{24},tolerance:1e-6,warm_start,contacts:2},E::SweepBegin];
    if arm{v.extend([E::ArmSweepBegin,E::ArmSweepEnd{max_update_squared:2.5e-13}]);}
    v.extend([E::SweepEnd{max_update_squared:2.5e-13},E::SolveEnd{returned_update_norm:5e-7}]);v}
fn events(local:bool,split:bool)->Vec<E>{
    let mut v=vec![E::TickBegin,E::BeforeActuation,E::AfterActuation,E::AfterWarm,E::GlobalBegin];
    if split{v.extend(solve(false,false,true));}v.extend(solve(true,false,!split));v.push(E::GlobalEnd);
    if local{v.push(E::LocalBegin);v.extend(solve(true,true,false));v.push(E::LocalEnd);}
    v.extend([E::ArmBegin,E::LinearVelocity,E::LinearPosition]);
    for joint in 0..6{v.push(E::JointIntegrate{joint});}
    v.extend([E::ArmEnd,E::DriftBegin,E::DriftEnd,E::RepairBegin,
        E::ArmRepairBegin,E::ArmRepairEnd,E::PileRepairBegin,E::PileRepairEnd,E::RepairEnd,E::TickEnd]);v
}
#[test]
fn stage_accounting_pure_phase_order_and_counts(){
    let mut results=Vec::new();
    for (local,split) in [(false,false),(false,true),(true,false),(true,true)]{
        let mut m=Machine::default();for step in [1280,1281]{m.open(step).unwrap();for e in events(local,split){m.accept(e).unwrap();}}
        assert!(m.complete());assert_eq!(m.call_count,2*(1+usize::from(local)+usize::from(split)));
        assert!(m.calls[..m.call_count].iter().all(|c|c.actual_sweeps==1&&c.returned_update_norm==Some(5e-7)));
        results.push(json!({"local":local,"split":split,"complete":true,"calls":m.call_count,"passed":true}));
    }
    let base=events(true,false);let mut negative=Vec::new();
    // Every required event removed, repeated, or swapped must fail closed.
    for i in 0..base.len(){
        if matches!(base[i],E::LinearVelocity|E::LinearPosition){continue;} // Conditional zero-or-more repairs.
        let mut removed=base.clone();removed.remove(i);
        let mut m=Machine::default();m.open(1280).unwrap();let rejected=removed.into_iter().any(|e|m.accept(e).is_err())||m.active||m.completed_ticks!=1;
        assert!(rejected);negative.push(json!({"kind":"removed-event","index":i,"rejected":true}));
    }
    for (name,stream) in [
        ("inconsistent-early-return",{let mut v=base.clone();let i=v.iter().position(|e|matches!(e,E::SolveEnd{..})).unwrap();v[i]=E::SolveEnd{returned_update_norm:0.5};v}),
        ("repeated-before-actuation",vec![E::TickBegin,E::BeforeActuation,E::BeforeActuation]),
        ("missing-after-actuation",vec![E::TickBegin,E::BeforeActuation,E::AfterWarm]),
        ("out-of-order-tickend",vec![E::TickBegin,E::TickEnd]),
        ("repair-end-without-begin",{let mut v=events(false,false);let i=v.iter().position(|e|matches!(e,E::ArmRepairBegin)).unwrap();v.remove(i);v}),
        ("repeated-solvebegin",{let mut v=base.clone();v.insert(6,v[5]);v}),
        ("repeated-armsweep",{let mut v=base.clone();let i=v.iter().position(|e|matches!(e,E::ArmSweepEnd{..})).unwrap();v.insert(i+1,E::ArmSweepBegin);v}),
    ]{
        let mut m=Machine::default();m.open(1280).unwrap();assert!(stream.into_iter().any(|e|m.accept(e).is_err()),"{name}");
        negative.push(json!({"kind":name,"rejected":true}));
    }
    let mut m=Machine::default();assert!(m.open(1281).is_err());m.open(1280).unwrap();assert!(m.open(1280).is_err());
    artifact("stage-phase-controls.json",&json!({"positive":results,"negative":negative,"native_calls":0}));
}
#[derive(Clone)]struct Shared{data:Rc<RefCell<Vec<u8>>>,writes:Rc<Cell<usize>>,fail_after:Option<usize>,panic_after:Option<usize>}
impl Shared{fn new()->Self{Self{data:Rc::new(RefCell::new(Vec::new())),writes:Rc::new(Cell::new(0)),fail_after:None,panic_after:None}}}
impl Write for Shared{
    fn write(&mut self,v:&[u8])->io::Result<usize>{let n=self.writes.get();self.writes.set(n+1);
        if self.panic_after.is_some_and(|x|n>=x){panic!("injected stage writer unwind");}
        if self.fail_after.is_some_and(|x|n>=x){return Err(io::Error::other("injected stage IO"));}
        self.data.borrow_mut().extend_from_slice(v);Ok(v.len())}
    fn flush(&mut self)->io::Result<()>{Ok(())}
}
struct Bad(bool);
impl Serialize for Bad{fn serialize<S:serde::Serializer>(&self,_:S)->Result<S::Ok,S::Error>{
    if self.0{panic!("injected stage serialization unwind");}Err(serde::ser::Error::custom("injected serialization error"))}}
#[test]
fn stage_accounting_pure_bounds_errors_unwinds_disabled(){
    assert!(stage::take().is_none());let evaluated=Cell::new(0);
    stage::record(E::TickBegin,||{evaluated.set(1);vec![1.,2.,3.]});assert!(stage::capture(||evaluated.set(2)).is_none());
    assert_eq!(evaluated.get(),0);assert!(!stage::enabled());
    let mut outcomes=Vec::new();
    for (name,cap,event_cap,bad,writer_fail,writer_panic) in [
        ("event-cap",100000,0,None,false,false),("output-cap",8,100,None,false,false),
        ("returned-serialization-error",100000,100,Some(false),false,false),
        ("serialization-unwind",100000,100,Some(true),false,false),
        ("IO-error",100000,100,None,true,false),("IO-unwind",100000,100,None,false,true),
    ]{
        let mut sink=Shared::new();sink.fail_after=writer_fail.then_some(1);sink.panic_after=writer_panic.then_some(1);
        let mut r=Recorder::new(Box::new(sink.clone()),cap,event_cap).unwrap();r.open(1280).unwrap();
        let result=if let Some(v)=bad{r.push(E::TickBegin,&Bad(v))}else{r.push(E::TickBegin,&[1.,2.,3.])};
        assert!(result.is_err(),"{name}");let status=r.status();assert!(status.failure.is_some()&&!status.accounting_complete&&status.events==0);
        assert!(sink.data.borrow().len()as u64<=status.reserved_bytes);assert!(r.open(1280).is_err());
        if name=="event-cap"||name=="output-cap"{assert_eq!(sink.data.borrow().len(),8);}
        outcomes.push(json!({"case":name,"status":status,"passed":true}));
    }
    let sink=Shared::new();let mut r=Recorder::new(Box::new(sink.clone()),100000000,1000).unwrap();r.open(1280).unwrap();
    let large=vec![7u8;super::continuation_view::DATA_CAP+1];assert!(r.push(E::TickBegin,&large).is_err());assert_eq!(sink.data.borrow().len(),8);
    let sink=Shared::new();let r=Recorder::new(Box::new(sink.clone()),10000000,1000).unwrap();stage::install(r).unwrap();stage::open_tick(1280).unwrap();
    let caught=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||stage::record::<()>(E::TickBegin,||panic!("injected event callback unwind"))));
    assert!(caught.is_err());let r=stage::take().unwrap();assert!(r.status().failure.is_some());assert!(!stage::enabled());
    let sink=Shared::new();let mut r=Recorder::new(Box::new(sink.clone()),10000000,1000).unwrap();
    let unchanged=[1.0f64,-0.0,3.0];let before=unchanged.map(f64::to_bits);
    for step in [1280,1281]{r.open(step).unwrap();for event in events(true,true){r.push(event,&unchanged).unwrap();}}
    assert_eq!(unchanged.map(f64::to_bits),before);assert!(r.status().accounting_complete);
    bytes("stage-opaque-complete.typed",&sink.data.borrow());
    artifact("stage-recorder-controls.json",&json!({"cases":outcomes,"disabled_callback_sideeffects":0,
        "typed_payload_bound_rejected_before_output":true,"callback_unwind_recorded":true,"complete_opaque_stream_status":r.status(),"native_calls":0}));
}
#[test]
fn stage_accounting_pure_finalization_reporting(){
    let mut cases=Vec::new();let mut failed_expectations=Vec::new();
    for (name,mode,fallback_mode,initial_complete,prior_errors) in [
        ("success_complete",0,0,true,false),("returned_error_clears_complete",1,0,true,false),
        ("ordinary_unwind_clears_complete",2,0,true,false),("success_keeps_prior_incomplete",0,0,false,true),
        ("returned_error_preserves_prior_errors",1,0,false,true),("ordinary_unwind_preserves_prior_errors",2,0,false,true),
        ("primary_and_fallback_returned_errors",1,1,true,false),("fallback_unwind_preserves_prior_errors",1,2,false,true),
    ]{
        let mut result=json!({"accounting_complete":initial_complete,
            "run_error":if prior_errors{json!({"kind":"PRIOR_RUN_ERROR"})}else{json!(null)},
            "control_mismatch":if prior_errors{json!({"boundary":1,"offset":17})}else{json!(null)},
            "independent_boundary_errors":if prior_errors{json!(["prior boundary error"])}else{json!([])},
            "recorder":if prior_errors{json!({"failure":"prior recorder failure"})}else{json!({"failure":null})},
            "terminal_errors":if prior_errors{json!(["prior terminal error"])}else{json!([])}});
        let prior=result.clone();let writes=RefCell::new(Vec::new());
        let finalized=stage::finalize_result(&mut result,|path,value|{
            writes.borrow_mut().push((path.to_owned(),value.clone()));
            if path=="result.json"{match mode{1=>return Err(io::Error::other("injected final write returned error")),2=>panic!("injected final write unwind"),_=>{}}}
            else{match fallback_mode{1=>return Err(io::Error::other("injected fallback returned error")),2=>panic!("injected fallback unwind"),_=>{}}}Ok(())
        });
        let expected_complete=initial_complete&&mode==0;
        let complete_truthful=result["accounting_complete"]==expected_complete;
        let printed_truthful=serde_json::from_str::<serde_json::Value>(&result.to_string()).unwrap()["accounting_complete"]==expected_complete;
        let prior_preserved=["run_error","control_mismatch","independent_boundary_errors","recorder","terminal_errors"].iter().all(|k|result[*k]==prior[*k]);
        let expected_process_pass=initial_complete&&mode==0;
        let exact_assert_behavior=(initial_complete&&finalized.final_error.is_none())==expected_process_pass;
        let writes=writes.into_inner();let fallback=mode==0||(writes.len()==2&&writes[1].0=="emergency-result.json"&&writes[1].1["accounting_complete"]==false&&writes[1].1["prior_result"]["accounting_complete"]==false);
        let passed=complete_truthful&&printed_truthful&&prior_preserved&&exact_assert_behavior&&fallback&&(finalized.fallback_error.is_some()==(fallback_mode!=0));
        if !passed{failed_expectations.push(name);}
        cases.push(json!({"case":name,"passed":passed,"expected_complete":expected_complete,"retained_complete":result["accounting_complete"],
            "printed_complete_truthful":printed_truthful,"prior_classifications_preserved":prior_preserved,"exact_process_assert_behavior":exact_assert_behavior,
            "fallback_truthful_when_needed":fallback,"final_error":finalized.final_error,"fallback_error":finalized.fallback_error,"retained_result":result}));
    }
    artifact("stage-finalization-controls.json",&json!({"cases":cases,"failed_expectations":failed_expectations,"native_calls":0}));
    assert!(failed_expectations.is_empty(),"finalization reporting failed expectations: {failed_expectations:?}");
}
#[test]
#[ignore="data-dependent PURE ordinary comparison sidecars only; no native World"]
fn stage_accounting_pure_existing_three_control_views(){
    let input=std::env::var("LEGOPHYS_STAGE_PURE_CONTROL_DELTA").expect("existing ordinary common-view delta, NEVER native snapshot");
    assert!(Path::new(&input).extension().is_some_and(|p|p=="delta"));
    let mut baseline=Baseline::new(std::fs::File::open(input).unwrap());let mut cases=Vec::new();
    for frame in 0..3{
        let expected=baseline.next().unwrap();assert_eq!(&expected[..8],b"LGCMPV1\0");
        let actual=expected.to_vec();let same=super::continuation_control::compare_then_record(Some(expected),&actual,||Ok(()));assert!(!same.stop());
        let mut changed=actual.clone();let last=changed.len()-1;changed[last]^=1;
        let different=super::continuation_control::compare_then_record(Some(expected),&changed,||Err(io::Error::other("injected boundary IO")));
        assert_eq!(different.difference,Some(last));assert!(different.telemetry_failure.is_some());
        bytes(&format!("real-control-{frame}.view"),expected);
        cases.push(json!({"frame":frame,"bytes":expected.len(),"exact_replay":true,"changed_bit_and_IO_independently_rejected":true}));
    }
    assert!(baseline.next().is_err());artifact("stage-existing-control-views.json",&json!({"cases":cases,"native_calls":0}));
}
#[test]
fn stage_accounting_pure_vector_sums_and_baseline_bytes(){
    let initial=[1.,2.,3.];let deltas=[[0.25,-0.5,1.],[0.5,0.25,-0.5],[-0.25,0.25,-0.5]];
    let final_state=[1.5,2.,3.];let sum=std::array::from_fn::<_,3,_>(|i|initial[i]+deltas.iter().map(|d|d[i]).sum::<f64>());
    assert_eq!(sum,final_state);let tampered=[sum[0]+0.25,sum[1],sum[2]];assert_ne!(tampered,final_state);
    let path=std::env::temp_dir().join(format!("legophys-stage-pure-delta-{}",std::process::id()));
    let mut encoded=Vec::new();let mut old=Vec::new();let states=[vec![1u8,2,3],vec![8,9,10,11,12],vec![1]];
    for next in &states{super::continuation_evidence::write_delta(&mut encoded,&old,next).unwrap();old=next.clone();}
    {let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();f.write_all(&encoded).unwrap();}
    let mut baseline=Baseline::new(std::fs::File::open(&path).unwrap());for next in &states{assert_eq!(baseline.next().unwrap(),next);}
    assert!(baseline.next().is_err());drop(baseline);std::fs::remove_file(&path).unwrap();
    let mut rejects=0;
    for (name,data) in [("truncated",vec![0;23]),("wrong-base",{let mut v=encoded.clone();v[0]=1;v}),
        ("too-large",{let mut v=encoded.clone();v[8..16].copy_from_slice(&((super::continuation_view::DATA_CAP+1)as u64).to_le_bytes());v}),
        ("bad-span",{let mut v=encoded.clone();v[24..32].copy_from_slice(&100u64.to_le_bytes());v})]{
        let p=path.with_extension(name);{let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(&p).unwrap();f.write_all(&data).unwrap();}
        let mut b=Baseline::new(std::fs::File::open(&p).unwrap());assert!(b.next().is_err());rejects+=1;drop(b);std::fs::remove_file(p).unwrap();
    }
    bytes("stage-baseline-ordinary.delta",&encoded);
    artifact("stage-vector-baseline-controls.json",&json!({"exact_vector_sum":true,"changed_delta_rejected":true,"three_baseline_records_exact":true,
        "expansion_shrink_and_record_limit":true,"malformed_baselines_rejected":rejects,"native_calls":0}));
}
