//! Harness-only orchestration. Opaque bytes/callbacks only; no native World.
use super::continuation_view::first_difference;
use std::io;

#[derive(Debug,serde::Serialize)]
pub(super) struct Failure{pub kind:&'static str,pub message:String}
// Ordinary unwind recovery only, not abort/OOM/kill or IO atomicity.
pub(super) fn guarded<T>(f:impl FnOnce()->io::Result<T>)->Result<T,Failure>{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)){
        Ok(Ok(v))=>Ok(v),Ok(Err(e))=>Err(Failure{kind:"RETURNED_ERROR",message:e.to_string()}),
        Err(_)=>Err(Failure{kind:"ORDINARY_UNWIND",message:"attempt panicked; partial output/state may remain".into()}),
    }
}
#[derive(Debug)]
pub(super) struct Inspection{pub difference:Option<usize>,pub telemetry_failure:Option<Failure>}
impl Inspection{pub fn stop(&self)->bool{self.difference.is_some()||self.telemetry_failure.is_some()}}
// The comparison MUST finish before the fallible telemetry callback is invoked.
// A failed callback cannot erase an already available exact difference.
pub(super) fn compare_then_record(reference:Option<&[u8]>,actual:&[u8],record:impl FnOnce()->io::Result<()>)->Inspection{
    let difference=reference.and_then(|r|first_difference(r,actual));
    let telemetry_failure=guarded(record).err();Inspection{difference,telemetry_failure}
}
// Used by real terminal phases and by the injected-error/unwind PURE fixtures.
pub(super) fn terminal_phases<C,T>(context:&mut C,encode:impl FnOnce(&mut C)->io::Result<()>,capture:impl FnOnce(&mut C)->io::Result<T>)
    ->(Option<Failure>,Result<T,Failure>){
    let encode_error=guarded(||encode(context)).err();let captured=guarded(||capture(context));(encode_error,captured)
}

pub(super) fn recover_cases<C,T>(cases:&mut[C],mut attempt:impl FnMut(&mut C)->io::Result<T>)->Vec<Result<T,Failure>>{
    cases.iter_mut().map(|c|guarded(||attempt(c))).collect()
}
pub(super) fn recovery_summary(result:&serde_json::Value,offsets:Vec<serde_json::Value>)->serde_json::Value{
    serde_json::json!({"schema":"original05-best-effort-recovery-v1","reason":result["reason"],
        "run_status":result["status"],"run_error":result["error"],
        "captured_evolution_H_falsified":result["captured_evolution_H_falsified"],
        "independent_telemetry_errors":result["independent_telemetry_errors"],"actual_offsets":offsets,
        "terminal_work_not_yet_complete":true,"universal_crash_safety_or_IO_atomicity_claim":false})
}

#[cfg(test)]
mod tests{
    use super::*;
    use serde_json::json;
    use std::cell::RefCell;
    fn fail()->io::Error{io::Error::other("injected telemetry/capture error")}
    fn artifact(name:&str,v:&serde_json::Value){if let Some(root)=std::env::var_os("LEGOPHYS_CONTINUATION_PURE_OUTPUT"){
        let p=std::path::Path::new(&root).join(name);let f=std::fs::OpenOptions::new().write(true).create_new(true).open(p).unwrap();
        serde_json::to_writer_pretty(f,v).unwrap();}}
    #[test]
    fn live_restore_pure_control_compare_before_telemetry(){
        let mut outcomes=Vec::new();
        for (name,different,bad_io,expected_steps,expected_difference) in [
            ("A_diff_and_IO_error",Some(1),Some(1),[1,1,0],Some(1)),
            ("B_diff_and_IO_error",Some(2),Some(2),[1,1,1],Some(2)),
            ("equal_and_IO_error",None,Some(1),[1,1,0],None),
            ("A_diff_B_not_advanced",Some(1),None,[1,1,0],Some(1)),
            ("all_equal_order",None,None,[1,1,1],None),
        ]{
            // Ordinary byte fixtures; step is ONLY a callback counter.
            let trace=RefCell::new(Vec::new());let mut steps=[0;3];let mut views=[vec![],vec![],vec![]];let mut detected=None;let mut error=None;
            for i in 0..3{
                steps[i]+=1;trace.borrow_mut().push(format!("step-encode-{i}"));views[i]=if different==Some(i){vec![9,8,7]}else{vec![9,8,6]};
                let result=compare_then_record(if i==0{None}else{Some(&views[0])},&views[i],||{
                    trace.borrow_mut().push(format!("record-{i}"));if bad_io==Some(i){Err(fail())}else{Ok(())}});
                if result.difference.is_some(){detected=Some(i);assert_eq!(result.difference,Some(2));}
                let stop=result.stop();if result.telemetry_failure.is_some(){error=Some(i);}if stop{break;}
            }
            assert_eq!(steps,expected_steps,"{name}");assert_eq!(detected,expected_difference,"{name}");assert_eq!(error,bad_io,"{name}");
            let expected_trace=(0..3).filter(|i|steps[*i]==1).flat_map(|i|[format!("step-encode-{i}"),format!("record-{i}")]).collect::<Vec<_>>();
            assert_eq!(*trace.borrow(),expected_trace,"{name}");
            outcomes.push(json!({"case":name,"steps_are_opaque_callback_counts":steps,"difference_case":detected,"telemetry_error_case":error,"trace":trace.into_inner(),"passed":true}));
        }
        // A telemetry callback panic also cannot erase the prior comparison.
        let panic=compare_then_record(Some(b"original"),b"changed",||panic!("injected telemetry unwind"));
        assert_eq!(panic.difference,Some(0));assert_eq!(panic.telemetry_failure.unwrap().kind,"ORDINARY_UNWIND");
        artifact("control-ordering-pure.json",&json!({"cases":outcomes,"telemetry_unwind_retains_comparison":true,"native_World_calls":0}));
    }
    #[test]
    fn live_restore_pure_control_terminal_unwind_and_error(){
        let mut cases=Vec::new();
        for encode_fault in 0..3{for capture_fault in 0..3{
            let trace=RefCell::new(Vec::new());
            let prior=json!({"reason":{"kind":"CAPTURED_PHYSICS_EVOLUTION_DIFFERENCE","first_typed_byte_offset":17},"captured_evolution_H_falsified":true,
                "independent_telemetry_errors":[{"failure":"prior IO failure"}],"status":"STOPPED","error":"prior error"});
            let retained=recovery_summary(&prior,vec![json!({"case":"B","suffix_steps":0})]);
            let (encoded,captured)=terminal_phases(&mut (),|_|{trace.borrow_mut().push("encode");match encode_fault{1=>Err(fail()),2=>panic!("injected encode unwind"),_=>Ok(())}},
                |_|{trace.borrow_mut().push("capture");match capture_fault{1=>Err(fail()),2=>panic!("injected capture unwind"),_=>Ok(41)}});
            assert_eq!(*trace.borrow(),["encode","capture"]);assert_eq!(encoded.is_some(),encode_fault!=0);assert_eq!(captured.is_err(),capture_fault!=0);
            if let Some(f)=&encoded{assert_eq!(f.kind,if encode_fault==1{"RETURNED_ERROR"}else{"ORDINARY_UNWIND"});}
            if let Err(f)=&captured{assert_eq!(f.kind,if capture_fault==1{"RETURNED_ERROR"}else{"ORDINARY_UNWIND"});}
            // The actual recovery-summary builder retains both classifications.
            assert_eq!(retained["reason"],prior["reason"]);assert_eq!(retained["run_error"],prior["error"]);
            assert_eq!(retained["independent_telemetry_errors"],prior["independent_telemetry_errors"]);
            assert_eq!(retained["captured_evolution_H_falsified"],true);
            let later=guarded(||Ok(42)).unwrap();let emergency=guarded(||Ok(retained.clone())).unwrap();assert_eq!(later,42);assert_eq!(emergency,retained);
            cases.push(json!({"encode_fault":encode_fault,"capture_fault":capture_fault,"capture_attempted_after_encode_failure":true,"prior_classifications_retained":true,"later_case_and_emergency_attempted":true,"passed":true}));
        }}
        let mut attempted=Vec::new();let mut cases_to_attempt=[0,1,2];
        let results=recover_cases(&mut cases_to_attempt,|i|{attempted.push(*i);if *i==1{panic!("injected whole-case unwind")}Ok(*i)});
        assert_eq!(attempted,[0,1,2]);assert_eq!(results[0].as_ref().unwrap(),&0);assert_eq!(results[1].as_ref().unwrap_err().kind,"ORDINARY_UNWIND");assert_eq!(results[2].as_ref().unwrap(),&2);
        assert!(guarded::<()>(||Err(fail())).is_err());assert!(guarded::<()>(||panic!("injected summary unwind")).is_err());
        artifact("terminal-recovery-pure.json",&json!({"cases":cases,"per_case_unwind_continues_next":true,"summary_error_and_unwind_caught":true,"native_World_calls":0,"universal_crash_safety_claim":false}));
    }
}
