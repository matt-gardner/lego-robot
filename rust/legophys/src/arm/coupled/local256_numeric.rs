//! NUMERIC ONLY. No World/Robot/model constructor, snapshot load, FK or collision.
//! Loader/control PURE tests do not invoke the shared row core.
use super::{Row,Body,Q,V,M,row_sweep,normal_block,angular_block,active_chart,finite_integration};
use serde::{Serialize,Deserialize};
use serde_json::{json,Value};
use std::{io::{self,Write,Read},path::Path};

#[derive(Clone,Copy,Debug,PartialEq,Eq)]struct Bits(u64);
impl Bits{fn val(self)->f64{f64::from_bits(self.0)}fn of(v:f64)->Self{Self(v.to_bits())}}
impl Serialize for Bits{fn serialize<S:serde::Serializer>(&self,s:S)->Result<S::Ok,S::Error>{s.serialize_str(&format!("{:016x}",self.0))}}
impl<'de> Deserialize<'de> for Bits{fn deserialize<D:serde::Deserializer<'de>>(d:D)->Result<Self,D::Error>{
    let s=String::deserialize(d)?;
    if s.len()!=16||!s.bytes().all(|c|c.is_ascii_digit()||(b'a'..=b'f').contains(&c)){return Err(serde::de::Error::custom("expected16lowercasehex f64bits"));}
    let n=u64::from_str_radix(&s,16).map_err(serde::de::Error::custom)?;
    if !f64::from_bits(n).is_finite(){return Err(serde::de::Error::custom("nonfinite numeric input"));}Ok(Self(n))
}}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct RawRow{approach_speed:Bits,angular:[Bits;18],spin_response:[Bits;18],torque:[Bits;3],gap:Bits,slot:[usize;4],
    arm:[Bits;3],normal:[Bits;3],jac:[Bits;18],response:[Bits;18],k:[Bits;9],impulse:[Bits;3]}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct RawBody{velocity:[Bits;3],spin:[Bits;3],inverse_mass:Bits,inverse_inertia:[Bits;9]}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct State{q:[Bits;6],dq:[Bits;6],rows:Vec<RawRow>,bodies:Vec<RawBody>}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct Dynamic{dq:[Bits;6],body_velocity:[Bits;3],body_spin:[Bits;3],impulses:[[Bits;3];3],torques:[[Bits;3];3]}
impl State{
    fn set(&mut self,d:&Dynamic){self.dq=d.dq;self.bodies[52].velocity=d.body_velocity;self.bodies[52].spin=d.body_spin;
        for (i,row)in self.rows.iter_mut().enumerate(){row.impulse=d.impulses[i];row.torque=d.torques[i];}}
    fn dynamic(&self)->Dynamic{Dynamic{dq:self.dq,body_velocity:self.bodies[52].velocity,body_spin:self.bodies[52].spin,
        impulses:std::array::from_fn(|i|self.rows[i].impulse),torques:std::array::from_fn(|i|self.rows[i].torque)}}
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct Flags{paired:bool,legacy:bool,original:bool,normal_block:bool,angular_block:bool,projected_warm:bool,old_active:bool,finite:bool}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct Provenance{stage_stream_sha256:String,input_payload_sha256:String,expected_512_records_sha256:String,local_end_payload_sha256:String}
#[derive(Clone,Debug,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct Input{schema:String,source:Provenance,prepare_step:usize,target:usize,flags:Flags,local_contacts:usize,sweeps:usize,tolerance_bits:Bits,state:State}
#[derive(Clone,Debug,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct Sweep{sweep:usize,begin_sequence:usize,end_sequence:usize,before:Dynamic,after:Dynamic,update_squared:Bits}
#[derive(Clone,Debug,Serialize,Deserialize)]#[serde(deny_unknown_fields)]
struct Expected{schema:String,source:Provenance,static_fields_verified_unchanged:bool,sweeps:Vec<Sweep>,local_end:Dynamic,local_end_sequence:usize,returned_update_norm:Bits}
fn err(s:&str)->io::Error{io::Error::other(s)}
fn load<T:for<'de>Deserialize<'de>>(p:&Path)->io::Result<T>{
    const CAP:u64=2*1024*1024;let f=std::fs::File::open(p)?;if f.metadata()?.len()>CAP{return Err(err("numeric packet exceeds2MiB"));}
    let mut bytes=Vec::new();f.take(CAP+1).read_to_end(&mut bytes)?;if bytes.len()as u64>CAP{return Err(err("numeric packet grew above cap"));}
    serde_json::from_slice(&bytes).map_err(io::Error::other)
}
fn validate(input:&Input,expected:&Expected)->io::Result<()>{
    if input.schema!="legophys-local256-input-v1"||expected.schema!="legophys-local256-expected-v1"||input.prepare_step!=1280||input.target!=52
        ||input.local_contacts!=0||input.sweeps!=256||input.state.rows.len()!=3||input.state.bodies.len()!=101
        ||expected.sweeps.len()!=256||expected.local_end_sequence!=1181||!expected.static_fields_verified_unchanged
        ||input.source!=expected.source||input.tolerance_bits.0!=0x3eb0c6f7a0b5ed8d{return Err(err("wrong schema/population/provenance/control"));}
    let flags=&input.flags;
    if !flags.paired||flags.legacy||flags.original||flags.normal_block||flags.angular_block||flags.projected_warm||flags.old_active||flags.finite{return Err(err("wrong captured flags"));}
    if input.source.stage_stream_sha256!="f96c9f6bc29ced96a3c568cb689056cff548097ad46a71106d6c75583d6b1bd7"
        ||input.source.input_payload_sha256!="e7b39ed89fe72a21a8cd47ccc3bc16c6db05810d0147493f7d770b8b28e34b02"
        ||input.source.expected_512_records_sha256!="1aa0e4d07ef2cf002827fdb429c6e6516a5ba8a3a72a714c40e76b748a2269e5"
        ||input.source.local_end_payload_sha256!="b9790ad197565b8f30ca868aef8a41aa9507665db8a6156e80e9104ed27932d0"{return Err(err("not frozen source packet"));}
    let slots=[[4,52,4,0],[5,52,0,0],[5,52,3,0]];
    if !input.state.rows.iter().zip(slots).all(|(r,s)|r.slot==s)||input.state.rows[0].approach_speed.val()<=0.
        ||input.state.rows[1..].iter().any(|r|r.approach_speed.val()!=0.){return Err(err("wrong row identities/order/modes"));}
    let mut previous=input.state.dynamic();
    for (i,s)in expected.sweeps.iter().enumerate(){
        if s.sweep!=i+1||s.begin_sequence!=157+4*i||s.end_sequence!=158+4*i||s.before!=previous
            ||s.update_squared.val()<=input.tolerance_bits.val()*input.tolerance_bits.val(){return Err(err("broken expected sweep chain/order/stop condition"));}
        previous=s.after.clone();
    }
    if previous!=expected.local_end||Bits::of(expected.sweeps.last().unwrap().update_squared.val().sqrt())!=expected.returned_update_norm{return Err(err("LocalEnd/returned norm not final captured state"));}Ok(())
}
// Numeric components only: never create Robot/model/World or recalculate operators.
struct Problem{q:[Bits;6],dq:Q,rows:Vec<Row>,bodies:Vec<Body>,paired:bool,legacy:bool}
impl Problem{
    fn from_raw(i:&Input)->Self{let s=&i.state;
        Self{q:s.q,dq:Q::from_column_slice(&s.dq.map(Bits::val)),paired:i.flags.paired,legacy:i.flags.legacy,
            rows:s.rows.iter().map(|r|Row{approach_speed:r.approach_speed.val(),angular:super::Jacobian::from_column_slice(&r.angular.map(Bits::val)),
                spin_response:super::Jacobian::from_column_slice(&r.spin_response.map(Bits::val)),torque:V::from_column_slice(&r.torque.map(Bits::val)),
                gap:r.gap.val(),slot:(r.slot[0],r.slot[1],r.slot[2],r.slot[3]),arm:V::from_column_slice(&r.arm.map(Bits::val)),normal:V::from_column_slice(&r.normal.map(Bits::val)),
                jac:super::Jacobian::from_column_slice(&r.jac.map(Bits::val)),response:super::Jacobian::from_column_slice(&r.response.map(Bits::val)),
                k:M::from_column_slice(&r.k.map(Bits::val)),impulse:V::from_column_slice(&r.impulse.map(Bits::val)),mu:1.}).collect(),
            bodies:s.bodies.iter().map(|b|Body{velocity:V::from_column_slice(&b.velocity.map(Bits::val)),spin:V::from_column_slice(&b.spin.map(Bits::val)),
                inverse_mass:b.inverse_mass.val(),inverse_inertia:M::from_column_slice(&b.inverse_inertia.map(Bits::val))}).collect()}
    }
    fn raw(&self)->State{
        fn bits<const N:usize>(v:&[f64])->[Bits;N]{assert_eq!(v.len(),N);std::array::from_fn(|i|Bits::of(v[i]))}
        State{q:self.q,dq:bits(self.dq.as_slice()),rows:self.rows.iter().map(|r|RawRow{approach_speed:Bits::of(r.approach_speed),angular:bits(r.angular.as_slice()),
            spin_response:bits(r.spin_response.as_slice()),torque:bits(r.torque.as_slice()),gap:Bits::of(r.gap),slot:[r.slot.0,r.slot.1,r.slot.2,r.slot.3],
            arm:bits(r.arm.as_slice()),normal:bits(r.normal.as_slice()),jac:bits(r.jac.as_slice()),response:bits(r.response.as_slice()),k:bits(r.k.as_slice()),impulse:bits(r.impulse.as_slice())}).collect(),
            bodies:self.bodies.iter().map(|b|RawBody{velocity:bits(b.velocity.as_slice()),spin:bits(b.spin.as_slice()),inverse_mass:Bits::of(b.inverse_mass),inverse_inertia:bits(b.inverse_inertia.as_slice())}).collect()}
    }
}
#[derive(Debug,Serialize)]struct Difference{path:String,expected:Value,actual:Value}
fn first(a:&Value,b:&Value,path:&str)->Option<Difference>{
    if a==b{return None;}
    match(a,b){
        (Value::Array(a),Value::Array(b))if a.len()==b.len()=>{for(i,(a,b))in a.iter().zip(b).enumerate(){if let Some(d)=first(a,b,&format!("{path}/{i}")){return Some(d);}}},
        (Value::Object(a),Value::Object(b))if a.keys().eq(b.keys())=>{for(k,a)in a{if let Some(d)=first(a,&b[k],&format!("{path}/{k}")){return Some(d);}}},_=>{}
    }Some(Difference{path:path.into(),expected:a.clone(),actual:b.clone()})
}
fn compare(p:&Problem,template:&State,d:&Dynamic)->Option<Difference>{
    if !p.paired||p.legacy{return Some(Difference{path:"/paired_legacy".into(),expected:json!([true,false]),actual:json!([p.paired,p.legacy])});}
    let actual=p.raw();let mut expected=template.clone();expected.set(d);
    if actual==expected{None}else{first(&serde_json::to_value(expected).unwrap(),&serde_json::to_value(actual).unwrap(),"")}
}
#[derive(Default,Serialize)]struct Progress{core_calls:usize,begins_compared:usize,ends_compared:usize,complete:bool,
    first_difference:Option<Difference>,update_difference:Option<Value>,last_actual_update_squared:Option<Bits>,error:Option<String>}
// Shared generic execution/comparison/stop path: PURE dummy callbacks and real
// baseline use this SAME driver; only the real ignored test supplies row_sweep.
fn drive<S>(state:&mut S,updates:&[Bits],tolerance_sq:f64,mut check:impl FnMut(&S,usize,bool)->Option<Difference>,
    mut step:impl FnMut(&mut S)->f64,mut record:impl FnMut(&Value)->io::Result<()>,p:&mut Progress){
    for (i,expected_update)in updates.iter().enumerate(){
        if let Some(d)=check(state,i,true){p.first_difference=Some(d);return;}p.begins_compared+=1;
        p.core_calls+=1;let update=step(state);let update_bits=Bits::of(update);p.last_actual_update_squared=Some(update_bits);
        p.first_difference=check(state,i,false);
        if update_bits!=*expected_update{p.update_difference=Some(json!({"sweep":i+1,"expected_bits":expected_update,"actual_bits":update_bits}));}
        let stop=p.first_difference.is_some()||p.update_difference.is_some();
        if !stop{p.ends_compared+=1;}
        let receipt=json!({"sweep":i+1,"bit_exact_begin":true,"bit_exact_end":!stop,"actual_update_squared_bits":update_bits,
            "source_begin_sequence":157+4*i,"source_end_sequence":158+4*i,"hashes_not_acceptance":true});
        if let Err(e)=record(&receipt){p.error=Some(e.to_string());return;}
        if stop{return;}
        if update<=tolerance_sq&&i+1<updates.len(){p.error=Some("unexpected earlier original native stop".into());return;}
    }p.complete=true;
}
fn flags()->io::Result<()>{let(n,c,w)=normal_block::inspection_flags();
    if n||c!=[0,0]||w||angular_block::enabled()||active_chart::enabled()||finite_integration::enabled(){return Err(err("actual original OFF flags/counters mismatch"));}Ok(())}
#[test]
#[ignore="ONE allocated NUMERIC-only256 baseline after loader/PURE qualification; never a World"]
fn original05_local256_original_core_once(){
    let input_path=std::env::var("LEGOPHYS_LOCAL256_INPUT").unwrap();let expected_path=std::env::var("LEGOPHYS_LOCAL256_EXPECTED").unwrap();
    let output=std::env::var("LEGOPHYS_LOCAL256_OUTPUT").unwrap();let source=std::env::var("LEGOPHYS_LOCAL256_SOURCE").unwrap();
    let binary=std::env::var("LEGOPHYS_LOCAL256_BINARY_SHA256").unwrap();
    let input:Input=load(Path::new(&input_path)).unwrap();let expected:Expected=load(Path::new(&expected_path)).unwrap();validate(&input,&expected).unwrap();
    std::fs::create_dir(&output).unwrap();let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&output).join("sweeps.jsonl")).unwrap();
    let mut problem=Problem::from_raw(&input);let mut p=Progress::default();let updates=expected.sweeps.iter().map(|s|s.update_squared).collect::<Vec<_>>();
    let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||normal_block::without_block(||{
        flags()?;
        drive(&mut problem,&updates,input.tolerance_bits.val()*input.tolerance_bits.val(),
            |state,i,before|{if let Err(e)=flags(){return Some(Difference{path:"/runtime_flags".into(),expected:json!("OFF"),actual:json!(e.to_string())});}
                compare(state,&input.state,if before{&expected.sweeps[i].before}else{&expected.sweeps[i].after})},
            |state|row_sweep::sweep(&mut state.rows,&mut state.dq,&mut state.bodies,state.paired,state.legacy),
            |r|{serde_json::to_writer(&mut file,r).map_err(io::Error::other)?;file.write_all(b"\n")?;file.flush()},&mut p);
        flags()?;Ok::<_,io::Error>(())
    })));
    match outcome{Ok(Ok(()))=>{},Ok(Err(e))=>p.error=Some(e.to_string()),Err(_)=>p.error=Some("ordinary numeric callback/core/IO unwind; partial state retained".into())}
    let local_end=if p.complete{compare(&problem,&input.state,&expected.local_end)}else{None};
    if local_end.is_some(){p.first_difference=local_end;p.complete=false;}
    let actual_returned=p.last_actual_update_squared.map(|v|Bits::of(v.val().sqrt()));
    if p.complete&&actual_returned!=Some(expected.returned_update_norm){p.update_difference=Some(json!({"final_returned_norm_expected":expected.returned_update_norm,"actual":actual_returned}));p.complete=false;}
    if p.error.is_some(){p.complete=false;}
    if !p.complete{let mut terminal=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&output).join("failed-terminal-numeric-state.json")).unwrap();serde_json::to_writer(&mut terminal,&problem.raw()).unwrap();}
    let passed=p.complete&&p.core_calls==256&&p.begins_compared==256&&p.ends_compared==256&&p.first_difference.is_none()&&p.update_difference.is_none()&&p.error.is_none();
    let report=json!({"schema":"original05-local256-numeric-result-v1","source":source,"binary_sha256":binary,"progress":p,"passed_bit_exact":passed,
        "numeric_only":true,"World_constructions_deserializations_steps":0,"geometry_FK_collision_calls":0,
        "input_packet":input_path,"expected_packet":expected_path,"mutable_and_immutable_f64_fields_per_state":1913,
        "actual_returned_update_norm_bits":actual_returned,"expected_returned_update_norm_bits":expected.returned_update_norm,
        "native_update_is_not_physical_law_residual_or_force":true,"old_slip_RED_not_repaired":true,"runtime_adopted":false});
    let mut result=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&output).join("result.json")).unwrap();serde_json::to_writer_pretty(&mut result,&report).unwrap();result.write_all(b"\n").unwrap();
    println!("LOCAL256_NUMERIC {report}");assert!(passed,"numeric reproduction differs/incomplete; STOP, no rerun or extra sweep");
}

#[cfg(test)]mod pure{
    use super::*;use std::cell::Cell;
    fn artifact(name:&str,value:&Value){if let Some(dir)=std::env::var_os("LEGOPHYS_LOCAL256_PURE_OUTPUT"){
        let f=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&dir).join(name)).unwrap();serde_json::to_writer_pretty(f,value).unwrap();}}
    #[test]
    #[ignore="data-dependent PURE rawbit numeric loader only; no row-core calls"]
    fn local256_pure_rawbit_schema_loader(){
        let input_path=std::env::var("LEGOPHYS_LOCAL256_INPUT").unwrap();let expected_path=std::env::var("LEGOPHYS_LOCAL256_EXPECTED").unwrap();
        let input:Input=load(Path::new(&input_path)).unwrap();let expected:Expected=load(Path::new(&expected_path)).unwrap();validate(&input,&expected).unwrap();
        let mut results=Vec::new();let source=serde_json::to_value(&input).unwrap();
        for (name,pointer,value)in [("wrong-schema","/schema",json!("new")),("wrong-row-id","/state/rows/0/slot/1",json!(53)),
            ("wrong-row-order","/state/rows/0/slot/0",json!(5)),("nonfinite-NaN","/state/dq/0",json!("7ff8000000000001")),
            ("nonfinite-Inf","/state/dq/0",json!("7ff0000000000000")),("malformed-hex","/state/dq/0",json!("bad")),
            ("uppercase-hex","/state/dq/0",json!("3FF0000000000000")),("wrong-flags","/flags/legacy",json!(true)),
            ("changed-finite-initial-bit","/state/dq/0",json!("0000000000000001"))]{
            let mut bad=source.clone();*bad.pointer_mut(pointer).unwrap()=value;
            let rejected=match serde_json::from_value::<Input>(bad){Ok(v)=>validate(&v,&expected).is_err(),Err(_)=>true};assert!(rejected,"{name}");results.push(json!({"case":name,"rejected":true}));
        }
        let mut extra=source.clone();extra["new_field"]=json!(0);assert!(serde_json::from_value::<Input>(extra).is_err());
        let mut bad_matrix=source.clone();bad_matrix["state"]["rows"][0]["angular"].as_array_mut().unwrap().pop();assert!(serde_json::from_value::<Input>(bad_matrix).is_err());
        let exp_source=serde_json::to_value(&expected).unwrap();
        for (name,pointer,value)in [("expected-order","/sweeps/0/begin_sequence",json!(158)),("expected-NaN","/sweeps/0/after/dq/0",json!("7ff8000000000000")),
            ("expected-chain","/sweeps/1/before/dq/0",json!("0000000000000001")),("expected-norm","/returned_update_norm",json!("0000000000000000")),
            ("expected-static-coverage","/static_fields_verified_unchanged",json!(false))]{
            let mut bad=exp_source.clone();*bad.pointer_mut(pointer).unwrap()=value;
            let rejected=match serde_json::from_value::<Expected>(bad){Ok(v)=>validate(&input,&v).is_err(),Err(_)=>true};assert!(rejected,"{name}");results.push(json!({"case":name,"rejected":true}));
        }
        let encoded=serde_json::to_vec(&input).unwrap();assert!(serde_json::from_slice::<Input>(&encoded[..encoded.len()-1]).is_err());
        let minus:Bits=serde_json::from_str("\"8000000000000000\"").unwrap();assert_eq!(minus.0,(-0.0f64).to_bits());
        let _:fn(&mut[Row],&mut Q,&mut[Body],bool,bool)->f64=row_sweep::sweep; // compile binding ONLY, never call core in PURE
        artifact("loader-controls.json",&json!({"cases":results,"unknown_field_truncation_rejected":true,"signed_zero_bits_preserved":true,"core_function_bound_not_executed":true,"row_core_calls":0}));
    }
    #[test]fn local256_pure_driver_first_divergence_stop(){
        let mut results=Vec::new();
        for (name,fail_before,fail_after,io_fail,panic_at,calls_expected)in [
            ("all-equal",None,None,None,None,3),("before-zero",Some(0),None,None,None,0),
            ("after-first",None,Some(0),None,None,1),("before-second",Some(1),None,None,None,1),
            ("IO-after-first",None,None,Some(0),None,1),("unwind-first",None,None,None,Some(0),1),
        ]{
            let mut state=0usize;let mut p=Progress::default();let records=Cell::new(0);
            let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||drive(&mut state,&[Bits::of(1.);3],1e-12,
                |_,i,b|if (b&&fail_before==Some(i))||(!b&&fail_after==Some(i)){Some(Difference{path:"/opaque".into(),expected:json!(1),actual:json!(2)})}else{None},
                |s|{if panic_at==Some(*s){panic!("injected dummy callback unwind");}*s+=1;1.},
                |_|{let i=records.get();records.set(i+1);if io_fail==Some(i){Err(err("injected dummy IO"))}else{Ok(())}},&mut p)));
            if outcome.is_err(){p.error=Some("injected ordinary unwind".into());}
            assert_eq!(p.core_calls,calls_expected,"{name}");assert_eq!(p.complete,name=="all-equal");
            results.push(json!({"case":name,"dummy_callback_calls":p.core_calls,"passed":true}));
        }
        artifact("driver-controls.json",&json!({"cases":results,"callbacks_opaque_only":true,"row_core_calls":0}));
    }
}
