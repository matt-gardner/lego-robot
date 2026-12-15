//! Test-only passive accounting, no World fields/observer flags/physics decisions.
//! Event payloads are ordinary typed numeric sidecars, NOT native snapshots.
use super::continuation_view::{Encoder,DATA_CAP};
use serde::Serialize;
use std::{cell::RefCell,io::{self,Write,Read}};
use crate::{Contact,V};
pub(super) const BOUNDARY_ROUTINE:u64=128*1024*1024;
pub(super) const STAGE_LIMIT:u64=super::continuation_evidence::TOTAL-super::continuation_evidence::TERMINAL_RESERVE-BOUNDARY_ROUTINE;
pub(super) const EVENT_CAP:u64=65536;
#[derive(Clone,Copy,Debug,Serialize)]
pub(crate) enum Event{
    TickBegin,BeforeActuation,AfterActuation,AfterWarm,GlobalBegin,GlobalEnd,LocalBegin,LocalEnd,
    ArmBegin,ArmEnd,DriftBegin,DriftEnd,RepairBegin,RepairEnd,TickEnd,
    SolveBegin{limit:usize,tolerance:f64,warm_start:bool,contacts:usize},
    SweepBegin,SweepEnd{max_update_squared:f64},SolveEnd{returned_update_norm:f64},
    ArmSweepBegin,ArmSweepEnd{max_update_squared:f64},
    LinearVelocity,LinearPosition,JointIntegrate{joint:usize},ArmRepairBegin,ArmRepairEnd,PileRepairBegin,PileRepairEnd,
}
#[derive(Clone,Copy,Debug,Serialize)]
pub(super) struct Failure{pub code:&'static str,pub raw_os_error:Option<i32>}
fn fail(code:&'static str)->Failure{Failure{code,raw_os_error:None}}
#[derive(Clone,Copy,Default,Debug,Serialize)]
pub(super) struct Call{pub tick:usize,pub local:bool,pub limit:usize,pub tolerance:f64,pub warm_start:bool,pub contacts:usize,
    pub actual_sweeps:usize,pub arm_sweeps:usize,pub returned_update_norm:Option<f64>}
#[derive(Clone,Copy,Default,Debug)]
pub(super) struct Machine{phase:u8,solve:bool,sweep:bool,arm:bool,arm_seen:bool,repair:u8,joints:usize,calls_this_stage:usize,
    pub calls:[Call;8],pub call_count:usize,pub completed_ticks:usize,pub active:bool,pub step:usize}
impl Machine{
    pub fn open(&mut self,step:usize)->Result<(),Failure>{
        if self.active||self.completed_ticks>=2||step!=1280+self.completed_ticks{return Err(fail("tick-order-or-count"));}
        self.phase=0;self.active=true;self.step=step;Ok(())
    }
    pub fn accept(&mut self,event:Event)->Result<(),Failure>{
        if !self.active{return Err(fail("event-outside-tick"));}
        let next=match event{
            Event::TickBegin if self.phase==0=>1,
            Event::BeforeActuation if self.phase==1=>2,
            Event::AfterActuation if self.phase==2=>3,
            Event::AfterWarm if self.phase==3=>4,
            Event::GlobalBegin if self.phase==4=>{self.calls_this_stage=0;5},
            Event::GlobalEnd if self.phase==5&&!self.solve&&self.calls_this_stage>=1=>6,
            Event::LocalBegin if self.phase==6=>{self.calls_this_stage=0;7},
            Event::LocalEnd if self.phase==7&&!self.solve&&self.calls_this_stage==1=>8,
            Event::ArmBegin if self.phase==6||self.phase==8=>{self.joints=0;9},
            Event::ArmEnd if self.phase==9&&self.joints==6=>10,
            Event::DriftBegin if self.phase==10=>11,
            Event::DriftEnd if self.phase==11=>12,
            Event::RepairBegin if self.phase==12=>13,
            Event::RepairEnd if self.phase==13&&self.repair==0=>14,
            Event::TickEnd if self.phase==14=>{self.completed_ticks+=1;self.active=false;15},
            Event::SolveBegin{limit,tolerance,warm_start,contacts} if (self.phase==5||self.phase==7)&&!self.solve=>{
                if self.call_count==self.calls.len()||limit==0||self.calls_this_stage>=2{return Err(fail("solve-count-or-limit"));}
                self.calls[self.call_count]=Call{tick:self.step,local:self.phase==7,limit,tolerance,warm_start,contacts,..Call::default()};
                self.call_count+=1;self.calls_this_stage+=1;self.solve=true;self.phase
            },
            Event::SweepBegin if self.solve&&!self.sweep=>{
                let c=&mut self.calls[self.call_count-1];if c.actual_sweeps>=c.limit{return Err(fail("sweep-limit"));}
                self.sweep=true;self.arm_seen=false;c.actual_sweeps+=1;self.phase
            },
            Event::ArmSweepBegin if self.sweep&&!self.arm&&!self.arm_seen=>{self.arm=true;self.arm_seen=true;self.calls[self.call_count-1].arm_sweeps+=1;self.phase},
            Event::ArmSweepEnd{..} if self.arm=>{self.arm=false;self.phase},
            Event::SweepEnd{..} if self.sweep&&!self.arm=>{self.sweep=false;self.phase},
            Event::SolveEnd{returned_update_norm} if self.solve&&!self.sweep&&!self.arm&&self.calls[self.call_count-1].actual_sweeps>0=>{
                let c=&mut self.calls[self.call_count-1];
                if c.actual_sweeps<c.limit&&!(returned_update_norm<=c.tolerance){return Err(fail("inconsistent-early-solve-return"));}
                c.returned_update_norm=Some(returned_update_norm);self.solve=false;self.phase
            },
            Event::LinearVelocity|Event::LinearPosition if self.phase==9=>self.phase,
            Event::JointIntegrate{joint} if self.phase==9&&joint==self.joints&&joint<6=>{self.joints+=1;self.phase},
            Event::ArmRepairBegin if self.phase==13&&self.repair==0=>{self.repair=1;self.phase},
            Event::ArmRepairEnd if self.phase==13&&self.repair==1=>{self.repair=0;self.phase},
            Event::PileRepairBegin if self.phase==13&&self.repair==0=>{self.repair=2;self.phase},
            Event::PileRepairEnd if self.phase==13&&self.repair==2=>{self.repair=0;self.phase},
            _=>return Err(fail("repeated-missing-out-of-order-event")),
        };self.phase=next;Ok(())
    }
    pub fn complete(&self)->bool{self.completed_ticks==2&&!self.active&&!self.solve&&!self.sweep&&!self.arm}
}
#[derive(Serialize)]
struct Envelope<'a,T:Serialize>{schema:&'static str,sequence:u64,prepare_step:usize,event:Event,data:&'a T}
#[derive(Serialize)]
pub(super) struct Status{pub events:u64,pub reserved_bytes:u64,pub last_written:Option<Event>,pub last_attempted:Option<Event>,
    pub failure:Option<Failure>,pub completed_ticks:usize,pub calls:Vec<Call>,pub accounting_complete:bool}
pub(super) struct Recorder{encoder:Encoder,writer:Box<dyn Write>,machine:Machine,events:u64,used:u64,cap:u64,event_cap:u64,
    last_written:Option<Event>,last_attempted:Option<Event>,failure:Option<Failure>}
impl Recorder{
    pub fn new(mut writer:Box<dyn Write>,cap:u64,event_cap:u64)->Result<Self,Failure>{
        if cap<8{return Err(fail("stage-budget-header"));}
        // All fixed arenas allocated before a future World exists.
        let encoder=Encoder::new().map_err(|_|fail("stage-arena-allocation"))?;
        writer.write_all(b"LGSTG1\0\0").map_err(|e|Failure{code:"stage-header-IO",raw_os_error:e.raw_os_error()})?;
        Ok(Self{encoder,writer,machine:Machine::default(),events:0,used:8,cap,event_cap,last_written:None,last_attempted:None,failure:None})
    }
    pub fn open(&mut self,step:usize)->Result<(),Failure>{if self.failure.is_some(){return Err(fail("recorder-already-failed"));}self.machine.open(step)}
    pub fn push<T:Serialize>(&mut self,event:Event,data:&T)->Result<(),Failure>{
        self.last_attempted=Some(event);
        if self.failure.is_some(){return Err(fail("recorder-already-failed"));}
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            if self.events>=self.event_cap{return Err(fail("event-cap"));}
            let mut next=self.machine;next.accept(event)?;
            self.encoder.encode(&Envelope{schema:"passive-stage-event-v1",sequence:self.events,prepare_step:self.machine.step,event,data},&())
                .map_err(|_|fail("stage-typed-payload-bound-or-schema"))?;
            if !self.encoder.order_bytes().is_empty(){return Err(fail("stage-event-must-not-have-comparison-exclusions"));}
            let bytes=self.encoder.bytes();let n=24u64+bytes.len()as u64;
            let used=self.used.checked_add(n).ok_or_else(||fail("stage-size-overflow"))?;
            if used>self.cap{return Err(fail("stage-output-budget"));}
            // Reservation precedes any record write. IO can leave explicit partials.
            self.used=used;
            for b in [&self.events.to_le_bytes()[..],&(self.machine.step as u64).to_le_bytes()[..],&(bytes.len()as u64).to_le_bytes()[..],bytes]{
                self.writer.write_all(b).map_err(|e|Failure{code:"stage-record-IO",raw_os_error:e.raw_os_error()})?;
            }
            self.writer.flush().map_err(|e|Failure{code:"stage-flush-IO",raw_os_error:e.raw_os_error()})?;
            self.machine=next;self.events+=1;self.last_written=Some(event);Ok(())
        }));
        let result=match result{Ok(v)=>v,Err(_)=>Err(fail("ordinary-stage-unwind"))};
        if let Err(f)=result{self.failure=Some(f);}result
    }
    pub fn status(&self)->Status{Status{events:self.events,reserved_bytes:self.used,last_written:self.last_written,last_attempted:self.last_attempted,
        failure:self.failure,completed_ticks:self.machine.completed_ticks,calls:self.machine.calls[..self.machine.call_count].to_vec(),
        accounting_complete:self.machine.complete()&&self.failure.is_none()}}
}
thread_local!{static ACTIVE:RefCell<Option<Recorder>>=const{RefCell::new(None)};}
pub(crate) fn enabled()->bool{ACTIVE.with(|s|s.borrow().as_ref().is_some_and(|r|r.machine.active))}
pub(crate) fn capture<T>(make:impl FnOnce()->T)->Option<T>{if enabled(){Some(make())}else{None}}
pub(super) fn install(recorder:Recorder)->Result<(),Failure>{ACTIVE.with(|s|{let mut s=s.borrow_mut();
    if s.is_some(){return Err(fail("recorder-already-installed"));}*s=Some(recorder);Ok(())})}
pub(super) fn take()->Option<Recorder>{ACTIVE.with(|s|s.borrow_mut().take())}
pub(super) fn open_tick(step:usize)->Result<(),Failure>{ACTIVE.with(|s|s.borrow_mut().as_mut().ok_or_else(||fail("no-recorder"))?.open(step))}
pub(crate) fn record<T:Serialize>(event:Event,make:impl FnOnce()->T){
    if !enabled(){return;} // Crucial: never evaluate callbacks while disabled.
    let failure=ACTIVE.with(|s|{let mut s=s.borrow_mut();let r=s.as_mut().unwrap();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||r.push(event,&make())));
        match result{Ok(Ok(()))=>None,Ok(Err(e))=>Some(e),Err(_)=>{let f=fail("ordinary-payload-callback-unwind");r.failure=Some(f);Some(f)}}});
    if let Some(f)=failure{panic!("PASSIVE_STAGE_ABORT {} {:?}",f.code,f.raw_os_error);}
}
pub(crate) struct ContactView<'a>(pub &'a[Contact]);
// Borrowed DTO, not a new native Contact serde implementation.
impl Serialize for ContactView<'_>{fn serialize<S:serde::Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
    use serde::ser::SerializeSeq;
    #[derive(Serialize)]struct View<'a>{pair:&'a[usize;2],arms:&'a[V;2],normal:&'a V,friction:f64,impulse:&'a V}
    let mut seq=s.serialize_seq(Some(self.0.len()))?;
    for c in self.0{seq.serialize_element(&View{pair:&c.pair,arms:&c.arms,normal:&c.normal,friction:c.friction,impulse:&c.impulse})?;}seq.end()
}}
// Bounded ordinary-byte delta replay for the three expected control sidecars.
// This is NOT a native World archive loader.
pub(super) struct Baseline{file:std::fs::File,frame:Vec<u8>,len:usize,records:usize}
impl Baseline{
    pub fn new(file:std::fs::File)->Self{Self{file,frame:vec![0;DATA_CAP],len:0,records:0}}
    pub fn next(&mut self)->io::Result<&[u8]>{
        fn u(f:&mut impl Read)->io::Result<u64>{let mut b=[0;8];f.read_exact(&mut b)?;Ok(u64::from_le_bytes(b))}
        if self.records>=3{return Err(io::Error::other("only three prospective baseline frames"));}
        let old=u(&mut self.file)?;let n=usize::try_from(u(&mut self.file)?).map_err(io::Error::other)?;let count=u(&mut self.file)?;
        if old!=self.len as u64||n>self.frame.len()||count>n as u64+1{return Err(io::Error::other("baseline bounds/base"));}
        if n>self.len{self.frame[self.len..n].fill(0);}let mut last=0;
        for _ in 0..count{let start=usize::try_from(u(&mut self.file)?).map_err(io::Error::other)?;let size=usize::try_from(u(&mut self.file)?).map_err(io::Error::other)?;
            let end=start.checked_add(size).ok_or_else(||io::Error::other("baseline range overflow"))?;
            if start<last||end>n{return Err(io::Error::other("baseline overlap/range"));}
            self.file.read_exact(&mut self.frame[start..end])?;last=end;
        }
        self.len=n;self.records+=1;Ok(&self.frame[..n])
    }
}

// Shared by the actual future harness and opaque PURE fault-injection tests.
// A failed final write must not leave the retained/printed result claiming
// complete; preserve every prior classification and attempt a guarded fallback.
pub(super) struct Finalization{
    pub final_error:Option<super::continuation_control::Failure>,
    pub fallback_error:Option<super::continuation_control::Failure>,
}
pub(super) fn finalize_result(result:&mut serde_json::Value,mut write:impl FnMut(&str,&serde_json::Value)->io::Result<()>)->Finalization{
    use super::continuation_control::guarded;
    let final_error=guarded(||write("result.json",result)).err();
    let fallback_error=if final_error.is_some(){
        result["accounting_complete"]=serde_json::Value::Bool(false);
        guarded(||write("emergency-result.json",&serde_json::json!({"prior_result":result,"final_error":final_error,"accounting_complete":false}))).err()
    }else{None};
    Finalization{final_error,fallback_error}
}
