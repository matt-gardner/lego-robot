//! PURE fixtures/ordinary captured JSON replay ONLY. No native World type/use.
use super::continuation_view::{Encoder,first_difference,fingerprint};
use super::continuation_evidence::{self as delta,Budget};
use serde::ser::{Serialize,Serializer,SerializeMap,SerializeStruct,SerializeSeq,SerializeTuple,SerializeTupleStruct,SerializeTupleVariant,SerializeStructVariant};
use serde_json::{json,Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::io::Write;

fn artifact(name:&str,v:&Value){if let Some(root)=std::env::var_os("LEGOPHYS_CONTINUATION_PURE_OUTPUT"){
    let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&root).join(name)).unwrap();
    serde_json::to_writer_pretty(&mut f,v).unwrap();f.write_all(b"\n").unwrap();}}
fn datafile(name:&str,v:&[u8]){if let Some(root)=std::env::var_os("LEGOPHYS_CONTINUATION_PURE_OUTPUT"){
    let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(Path::new(&root).join(name)).unwrap();f.write_all(v).unwrap();}}

#[derive(serde::Serialize)]
#[serde(rename="ObserverInspection")]
struct Observer{enabled:bool,instance_id:u64,epoch:u64,last:Option<u64>}
#[derive(serde::Serialize)]
#[serde(rename="ContinuationObservations")]
struct Observations{impulse_observer:Observer,current_capture_active:bool}
fn obs(id:u64)->Observations{Observations{impulse_observer:Observer{enabled:false,instance_id:id,epoch:0,last:None},current_capture_active:false}}

struct CapturedObserver<'a>(&'a Value);
impl Serialize for CapturedObserver<'_>{fn serialize<S:Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
    let mut c=s.serialize_struct("ObserverInspection",4)?;let v=self.0;
    c.serialize_field("enabled",&v["enabled"].as_bool().unwrap())?;c.serialize_field("instance_id",&v["instance_id"].as_u64().unwrap())?;
    c.serialize_field("epoch",&v["epoch"].as_u64().unwrap())?;c.serialize_field("last",&Replay(&v["last"]))?;c.end()}}
struct CapturedObservations<'a>{public:&'a Value,observational:&'a Value}
impl Serialize for CapturedObservations<'_>{fn serialize<S:Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
    let mut c=s.serialize_struct("ContinuationObservations",11)?;
    for (field,key)in [("poses","poses"),("velocities","velocities"),("arm_poses","arm_poses"),("arm_velocities","arm_velocities"),
        ("arm_contacts","arm_contacts"),("pick_state","target_pick_state"),("arm_depth","arm_depth")]{c.serialize_field(field,&Replay(&self.public[key]))?;}
    c.serialize_field("settlement_report",&self.observational["settlement"]["readonly_report"])?;
    c.serialize_field("impulse_observer",&CapturedObserver(&self.observational["impulse_observer"]))?;
    c.serialize_field("current_capture_active",&self.observational["impulse_observer"]["current_capture_active"].as_bool().unwrap())?;
    c.serialize_field("test_flags",&self.observational["test_flags"])?;c.end()}}

// A generic JSON-to-SERDE-CALLBACK replay, not native-state deserialization.
thread_local!{static INTERN:std::cell::RefCell<BTreeMap<String,&'static str>>=const{std::cell::RefCell::new(BTreeMap::new())};}
fn intern(s:&str)->&'static str{INTERN.with(|i|{let mut i=i.borrow_mut();if let Some(v)=i.get(s){return *v;}
    assert!(i.len()<4096&&s.len()<4096,"pure metadata interning bound");let v=Box::leak(s.to_owned().into_boxed_str());i.insert(s.to_owned(),v);v})}
struct Replay<'a>(&'a Value);
impl Serialize for Replay<'_>{
    fn serialize<S:Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
        use serde::ser::Error as _;
        let n=self.0;let k=n["kind"].as_str().ok_or_else(||S::Error::custom("missing kind"))?;
        let v=&n["value"];let meta=&n["meta"];
        let name=||intern(meta["name"].as_str().unwrap());let variant=||intern(meta["variant"].as_str().unwrap());
        let len=||meta["len"].as_u64().unwrap()as usize;
        macro_rules! int{($method:ident,$ty:ty)=>{s.$method(v.as_str().unwrap().parse::<$ty>().map_err(S::Error::custom)?)};}
        match k{
            "bool"=>s.serialize_bool(v.as_bool().unwrap()),"i8"=>int!(serialize_i8,i8),"i16"=>int!(serialize_i16,i16),
            "i32"=>int!(serialize_i32,i32),"i64"=>int!(serialize_i64,i64),"i128"=>int!(serialize_i128,i128),
            "u8"=>int!(serialize_u8,u8),"u16"=>int!(serialize_u16,u16),"u32"=>int!(serialize_u32,u32),"u64"=>int!(serialize_u64,u64),"u128"=>int!(serialize_u128,u128),
            "f32_bits"=>s.serialize_f32(f32::from_bits(u32::from_str_radix(v.as_str().unwrap(),16).map_err(S::Error::custom)?)),
            "f64_bits"=>s.serialize_f64(f64::from_bits(u64::from_str_radix(v.as_str().unwrap(),16).map_err(S::Error::custom)?)),
            "str"=>s.serialize_str(v.as_str().unwrap()),"char_u32"=>s.serialize_char(char::from_u32(u32::from_str_radix(v.as_str().unwrap(),16).map_err(S::Error::custom)?).ok_or_else(||S::Error::custom("invalid char"))?),
            "bytes_hex"=>{let text=v.as_str().unwrap();let b:Vec<_>=(0..text.len()).step_by(2).map(|i|u8::from_str_radix(&text[i..i+2],16).unwrap()).collect();s.serialize_bytes(&b)},
            "none"=>s.serialize_none(),"some"=>s.serialize_some(&Replay(v)),"unit"=>s.serialize_unit(),
            "unit_struct"=>s.serialize_unit_struct(name()),"unit_variant"=>s.serialize_unit_variant(name(),meta["index"].as_u64().unwrap()as u32,variant()),
            "newtype_struct"=>s.serialize_newtype_struct(name(),&Replay(v)),
            "newtype_variant"=>s.serialize_newtype_variant(name(),meta["index"].as_u64().unwrap()as u32,variant(),&Replay(v)),
            "seq"=>{let mut c=s.serialize_seq(meta["len"].as_u64().map(|n|n as usize))?;for x in n["values"].as_array().unwrap(){c.serialize_element(&Replay(x))?;}c.end()},
            "tuple"=>{let mut c=s.serialize_tuple(len())?;for x in n["values"].as_array().unwrap(){c.serialize_element(&Replay(x))?;}c.end()},
            "tuple_struct"=>{let mut c=s.serialize_tuple_struct(name(),len())?;for x in n["values"].as_array().unwrap(){c.serialize_field(&Replay(x))?;}c.end()},
            "tuple_variant"=>{let mut c=s.serialize_tuple_variant(name(),meta["index"].as_u64().unwrap()as u32,variant(),len())?;for x in n["values"].as_array().unwrap(){c.serialize_field(&Replay(x))?;}c.end()},
            "struct"=>{let mut c=s.serialize_struct(name(),len())?;for x in n["values"].as_array().unwrap(){c.serialize_field(intern(x[0].as_str().unwrap()),&Replay(&x[1]))?;}c.end()},
            "struct_variant"=>{let mut c=s.serialize_struct_variant(name(),meta["index"].as_u64().unwrap()as u32,variant(),len())?;for x in n["values"].as_array().unwrap(){c.serialize_field(intern(x[0].as_str().unwrap()),&Replay(&x[1]))?;}c.end()},
            "map"=>{let mut c=s.serialize_map(meta["len"].as_u64().map(|n|n as usize))?;for x in n["values"].as_array().unwrap(){c.serialize_entry(&Replay(&x[0]),&Replay(&x[1]))?;}c.end()},
            _=>Err(S::Error::custom("unsupported replay kind")),
        }
    }
}
fn field<'a>(n:&'a mut Value,key:&str)->&'a mut Value{
    &mut n["values"].as_array_mut().unwrap().iter_mut().find(|x|x[0]==key).unwrap()[1]
}
fn submap(n:&mut Value)->&mut Value{
    let pair=&mut field(n,"cache")["values"][0][1];
    let workspace=&mut field(pair,"workspace")["value"]["value"];field(workspace,"sub_detectors")
}
fn scalar(k:&str,v:&str)->Value{json!({"kind":k,"value":v})}
fn structure(name:&str,fields:Vec<(&str,Value)>)->Value{json!({"kind":"struct","meta":{"name":name,"len":fields.len()},"values":fields.into_iter().map(|(k,v)|json!([k,v])).collect::<Vec<_>>()})}
fn map(v:Vec<(Value,Value)>)->Value{json!({"kind":"map","meta":{"len":v.len()},"values":v.into_iter().map(|(k,v)|json!([k,v])).collect::<Vec<_>>()})}
fn detector(id:u64)->Value{structure("SubDetector",vec![("manifold_id",scalar("u64",&id.to_string())),("timestamp",json!({"kind":"bool","value":true}))])}
fn toy(variant:u32,reverse:bool)->Value{
    let name=match variant{3=>"CompositeShapeCompositeShapeContactManifoldsWorkspace",4=>"CompositeShapeShapeContactManifoldsWorkspace",_=>"HeightfieldShapeContactManifoldsWorkspace"};
    let key=|i:u32|if variant==3{json!({"kind":"tuple","meta":{"len":2},"values":[scalar("u32",&i.to_string()),scalar("u32","7")]})}else{scalar("u32",&i.to_string())};
    let mut entries=vec![(key(1),detector(0)),(key(2),detector(1))];if reverse{entries.reverse();}
    let workspace=structure(name,vec![("timestamp",json!({"kind":"bool","value":true})),("sub_detectors",map(entries))]);
    let workspace=json!({"kind":"some","value":{"kind":"newtype_variant","meta":{"name":"TypedWorkspaceData","index":variant,"variant":name},"value":workspace}});
    structure("World",vec![("cache",map(vec![(json!({"kind":"tuple","meta":{"len":2},"values":[scalar("u64","0"),scalar("u64","52")]}),structure("Pair",vec![("workspace",workspace)]))])), ("physics",scalar("f64_bits","0000000000000000"))])
}
fn unequal(a:&Value,b:&Value,oa:&impl Serialize,ob:&impl Serialize)->bool{
    let mut x=Encoder::new().unwrap();let mut y=Encoder::new().unwrap();
    match (x.encode(&Replay(a),oa),y.encode(&Replay(b),ob)){
        (Ok(()),Ok(()))=>first_difference(x.bytes(),y.bytes()).is_some(),_=>true}
}
fn first_f32_pointer(n:&Value,path:&str)->Option<String>{
    if n["kind"]=="f32_bits"{return Some(format!("{path}/value"));}
    match n{Value::Object(o)=>{for (k,v)in o{if let Some(p)=first_f32_pointer(v,&format!("{path}/{k}")){return Some(p);}}},
        Value::Array(a)=>{for (i,v)in a.iter().enumerate(){if let Some(p)=first_f32_pointer(v,&format!("{path}/{i}")){return Some(p);}}},_=>{}}None
}
fn visit(n:&mut Value,f:&mut impl FnMut(&mut Value)){
    f(n);if let Value::Object(v)=n{for (_,x)in v{visit(x,f);}}else if let Value::Array(v)=n{for x in v{visit(x,f);}}
}

#[test]
fn live_restore_pure_whitelist_and_observation_negatives(){
    let a=toy(4,false);let b=toy(4,true);let oa=obs(1);let ob=obs(2);let mut results=Vec::new();
    for variant in [3,4]{let a=toy(variant,false);let b=toy(variant,true);let mut x=Encoder::new().unwrap();let mut y=Encoder::new().unwrap();
        x.encode(&Replay(&a),&oa).unwrap();y.encode(&Replay(&b),&ob).unwrap();assert_eq!(x.bytes(),y.bytes());assert_ne!(x.order_bytes(),y.order_bytes());
        assert_eq!(x.stats.allowed_maps,1);results.push(json!({"case":format!("allowed_variant_{variant}_maporder_and_scoped_observer_id"),"passed":true}));}
    let mut cases:Vec<(&str,Value,Value,Observations,Observations)>=Vec::new();
    let mut bit=a.clone();field(&mut bit,"physics")["value"]=json!("0000000000000001");cases.push(("physics_bit",a.clone(),bit,obs(1),obs(1)));
    let mut key=a.clone();submap(&mut key)["values"][0][0]["value"]=json!("99");cases.push(("allowed_map_key_change",a.clone(),key,obs(1),obs(1)));
    let mut value=a.clone();field(&mut submap(&mut value)["values"][0][1],"manifold_id")["value"]=json!("8");cases.push(("allowed_map_value_change",a.clone(),value,obs(1),obs(1)));
    let mut timestamp=a.clone();field(&mut submap(&mut timestamp)["values"][0][1],"timestamp")["value"]=json!(false);cases.push(("pruning_timestamp_change",a.clone(),timestamp,obs(1),obs(1)));
    let mut duplicate=a.clone();let existing=submap(&mut duplicate)["values"][0][0].clone();submap(&mut duplicate)["values"][1][0]=existing;
    cases.push(("duplicate_serialized_allowed_key",a.clone(),duplicate,obs(1),obs(1)));
    let mut keytype=a.clone();submap(&mut keytype)["values"][0][0]["kind"]=json!("u64");cases.push(("unproved_allowed_key_type",a.clone(),keytype,obs(1),obs(1)));
    let mut field_extra=a.clone();let d=&mut submap(&mut field_extra)["values"][0][1];d["meta"]["len"]=json!(3);d["values"].as_array_mut().unwrap().push(json!(["extra",scalar("u64","0")]));
    cases.push(("fresh_allowed_value_field",a.clone(),field_extra,obs(1),obs(1)));
    let mut fresh=a.clone();fresh["meta"]["len"]=json!(3);fresh["values"].as_array_mut().unwrap().push(json!(["fresh_physics_field",scalar("u64","0")]));cases.push(("fresh_field",a.clone(),fresh,obs(1),obs(1)));
    let mut ty=a.clone();*field(&mut ty,"physics")=scalar("u64","0");cases.push(("physics_type",a.clone(),ty,obs(1),obs(1)));
    let mut path_a=a.clone();let mut path_b=b.clone();path_a["values"][0][0]=json!("not_cache");path_b["values"][0][0]=json!("not_cache");cases.push(("wrong_ancestor_path",path_a,path_b,obs(1),obs(1)));
    cases.push(("new_workspace_type",toy(1,false),toy(1,true),obs(1),obs(1)));
    let mut nonwhite=a.clone();let pair=field(&mut nonwhite,"cache")["values"][0][1].clone();
    field(&mut nonwhite,"cache")["values"].as_array_mut().unwrap().push(json!([{"kind":"tuple","meta":{"len":2},"values":[scalar("u64","0"),scalar("u64","53")]},pair]));field(&mut nonwhite,"cache")["meta"]["len"]=json!(2);
    let mut reversed=nonwhite.clone();field(&mut reversed,"cache")["values"].as_array_mut().unwrap().reverse();cases.push(("nonwhitelisted_map_order",nonwhite,reversed,obs(1),obs(1)));
    let row_a=structure("World",vec![("rows",json!({"kind":"seq","meta":{"len":2},"values":[scalar("u64","1"),scalar("u64","2")]}))]);
    let mut row_b=row_a.clone();field(&mut row_b,"rows")["values"].as_array_mut().unwrap().reverse();cases.push(("row_vector_order",row_a,row_b,obs(1),obs(1)));
    let mut plus=a.clone();field(&mut plus,"physics")["value"]=json!("8000000000000000");cases.push(("signed_zero",a.clone(),plus,obs(1),obs(1)));
    let nan_a=structure("World",vec![("n",scalar("f64_bits","7ff8123456789abc"))]);let nan_b=structure("World",vec![("n",scalar("f64_bits","7ff8123456789abd"))]);cases.push(("nan_payload",nan_a,nan_b,obs(1),obs(1)));
    let mut changed=obs(1);changed.impulse_observer.enabled=true;cases.push(("observer_enabled_overreach",a.clone(),a.clone(),obs(1),changed));
    let mut changed=obs(1);changed.impulse_observer.epoch=1;cases.push(("observer_epoch_overreach",a.clone(),a.clone(),obs(1),changed));
    let mut changed=obs(1);changed.impulse_observer.last=Some(0);cases.push(("observer_last_overreach",a.clone(),a.clone(),obs(1),changed));
    let mut changed=obs(1);changed.current_capture_active=true;cases.push(("observer_current_capture_overreach",a.clone(),a.clone(),obs(1),changed));
    let id_a=structure("World",vec![("instance_id",scalar("u64","1"))]);let id_b=structure("World",vec![("instance_id",scalar("u64","2"))]);cases.push(("physics_named_instance_id",id_a,id_b,obs(1),obs(1)));
    for (name,left,right,lo,ro)in cases{let rejected=unequal(&left,&right,&lo,&ro);results.push(json!({"case":name,"rejected":rejected,"passed":rejected}));}
    #[derive(serde::Serialize)]#[serde(rename="OtherObservations")]struct Wrong{impulse_observer:Observer}
    let bad_a=Wrong{impulse_observer:Observer{enabled:false,instance_id:1,epoch:0,last:None}};
    let bad_b=Wrong{impulse_observer:Observer{enabled:false,instance_id:2,epoch:0,last:None}};
    let rejected=unequal(&a,&a,&bad_a,&bad_b);results.push(json!({"case":"wrong_observer_scope","passed":rejected}));
    #[derive(serde::Serialize)]#[serde(rename="ContinuationObservations")]struct Extra{impulse_observer:Observer,current_capture_active:bool,extra_control_flag:u64}
    let extra=Extra{impulse_observer:Observer{enabled:false,instance_id:2,epoch:0,last:None},current_capture_active:false,extra_control_flag:0};
    let rejected=unequal(&a,&a,&obs(1),&extra);results.push(json!({"case":"fresh_observation_field_not_hidden","passed":rejected}));
    artifact("whitelist-negative-controls.json",&json!({"cases":results,"world_constructions_or_native_calls":0}));
    assert!(results.iter().all(|v|v["passed"]==true),"pure negative fixture admitted forbidden difference: {results:?}");
}

#[test]
fn live_restore_pure_delta_and_caps(){
    let mut records=Vec::new();let cases=vec![(vec![],vec![]),(vec![],b"abc".to_vec()),(b"abcdef".to_vec(),b"abXdeY!".to_vec()),(vec![7;4096],vec![8;4096]),(b"abc".to_vec(),vec![])];
    for (old,new)in cases{let mut encoded=Vec::new();delta::write_delta(&mut encoded,&old,&new).unwrap();assert_eq!(encoded.len()as u64,delta::delta_size(&old,&new).unwrap());
        assert_eq!(delta::apply_delta(&old,&encoded).unwrap(),new);records.push(json!({"old_bytes":old.len(),"new_bytes":new.len(),"delta_bytes":encoded.len(),"exact_reconstruction":true}));}
    let old=vec![0;128];let mut new=old.clone();new[1]=1;new[18]=2;new[36]=3;let mut encoded=vec![];delta::write_delta(&mut encoded,&old,&new).unwrap();
    assert_eq!(delta::apply_delta(&old,&encoded).unwrap(),new);let mut bad=encoded.clone();bad[0]=255;assert!(delta::apply_delta(&old,&bad).is_err());
    let mut b=Budget::new(64,16).unwrap();b.reserve(48,false).unwrap();assert!(b.reserve(1,false).is_err());assert_eq!(b.used,48);b.reserve(16,true).unwrap();assert!(b.reserve(1,true).is_err());assert_eq!(b.used,64);
    let mut tiny=Encoder::with_caps(8,8).unwrap();assert!(tiny.encode(&0u64,&0u64).is_err());assert!(tiny.bytes().len()<=8&&tiny.order_bytes().len()<=8);
    let mut tinyorder=Encoder::with_caps(8192,8).unwrap();assert!(tinyorder.encode(&Replay(&toy(4,false)),&obs(1)).is_err());assert!(tinyorder.order_bytes().len()<=8);
    let mut full=Budget::new(delta::TOTAL,delta::TERMINAL_RESERVE).unwrap();full.used=delta::TOTAL-delta::TERMINAL_RESERVE;
    delta::reserve_capture(&mut full,delta::TERMINAL_RESERVE-delta::SUMMARY_RESERVE,true).unwrap();
    let before=full.used;assert!(delta::reserve_capture(&mut full,1,true).is_err());assert_eq!(full.used,before);
    full.reserve(delta::SUMMARY_RESERVE,true).unwrap();assert_eq!(full.used,delta::TOTAL);
    let mut overmeta=toy(4,false);submap(&mut overmeta)["meta"]["len"]=json!(4097);
    assert!(Encoder::new().unwrap().encode(&Replay(&overmeta),&obs(1)).is_err());
    let mut deep=scalar("u64","0");for _ in 0..129{deep=json!({"kind":"newtype_struct","meta":{"name":"Depth"},"value":deep});}
    assert!(Encoder::new().unwrap().encode(&Replay(&deep),&obs(1)).is_err());
    delta::pure_writer_cap_checks().unwrap();
    artifact("delta-and-cap-controls.json",&json!({"cases":records,"budget_before_overrun":true,"actual_writer_output_unchanged_on_overrun_reject":true,"main_and_order_cap_before_write":true,
        "metadata4096_context128_caps_before_growth":true,"final1MiB_reserved_inside512MiB_terminal":true,"world_calls":0}));
}

#[test]
#[ignore="PURE ordinary captured-JSON fixture requires explicit path/output; zero World/native physics"]
fn live_restore_pure_existing_json_replay(){
    let folder=std::env::var("LEGOPHYS_CONTINUATION_PURE_CAPTURE").expect("existing captured JSON only, never native snapshot");let folder=Path::new(&folder);
    let mut e=Encoder::new().unwrap();let mut baseline:Option<Vec<u8>>=None;let mut first_order:Option<Vec<u8>>=None;let mut results=Vec::new();
    for label in ["O","A1","B1","A2","B2"].iter(){
        let v:Value=serde_json::from_slice(&std::fs::read(folder.join(format!("{label}-fields.json"))).unwrap()).unwrap();
        let public:Value=serde_json::from_slice(&std::fs::read(folder.join(format!("{label}-public.json"))).unwrap()).unwrap();
        let observational:Value=serde_json::from_slice(&std::fs::read(folder.join(format!("{label}-observational.json"))).unwrap()).unwrap();
        let proxy=CapturedObservations{public:&public,observational:&observational};
        let start=std::time::Instant::now();e.encode(&Replay(&v),&proxy).unwrap();let elapsed=start.elapsed().as_secs_f64();
        assert_eq!(e.stats.allowed_maps,496);assert_eq!(e.stats.world_f32_bits,112488);assert_eq!(e.stats.world_f64_bits,9563);
        artifact(&format!("{label}-pure-expected-observations.json"),&super::lossless_fields::capture(&proxy).unwrap());
        if let Some(b)=&baseline{assert_eq!(e.bytes(),b.as_slice(),"same typed JSON physics with ONLY maporder changes must match");}else{baseline=Some(e.bytes().to_vec());}
        datafile(&format!("{label}-pure-replayed.view"),e.bytes());datafile(&format!("{label}-pure-replayed.order"),e.order_bytes());
        if *label=="O"{first_order=Some(e.order_bytes().to_vec());}
        if *label=="A1"{let before=first_order.as_ref().unwrap();let mut d=Vec::new();delta::write_delta(&mut d,before,e.order_bytes()).unwrap();
            assert_eq!(delta::apply_delta(before,&d).unwrap(),e.order_bytes());datafile("real-order-change-before.bytes",before);
            datafile("real-order-change-after.bytes",e.order_bytes());datafile("real-order-change.delta",&d);}
        results.push(json!({"label":label,"input":"ordinary captured JSON; no native World constructed/loaded",
            "view_bytes":e.bytes().len(),"order_bytes":e.order_bytes().len(),"view_fnv64_diagnostic":format!("{:016x}",fingerprint(e.bytes())),
            "allowed_maps":e.stats.allowed_maps,"maps":e.stats.maps,"f32_bits":e.stats.f32_bits,"f64_bits":e.stats.f64_bits,
            "whole_world_maps":e.stats.world_maps,"whole_world_f32_bits":e.stats.world_f32_bits,"whole_world_f64_bits":e.stats.world_f64_bits,
            "max_context":e.stats.max_context,"encode_seconds_this_pure_fixture":elapsed,"no_static_geometry_omitted":true}));
    }
    // Fresh named field/path and new maptype changes cannot be ignored.
    let original:Value=serde_json::from_slice(&std::fs::read(folder.join("O-fields.json")).unwrap()).unwrap();
    let mut field_insert=original.clone();field_insert["meta"]["len"]=json!(field_insert["meta"]["len"].as_u64().unwrap()+1);
    field_insert["values"].as_array_mut().unwrap().push(json!(["unexpected_static_material_field",scalar("f64_bits","3ff0000000000000")]));
    assert!(unequal(&original,&field_insert,&obs(1),&obs(1)));drop(field_insert);
    let mut wrapped_o=original.clone();let mut wrapped_a:Value=serde_json::from_slice(&std::fs::read(folder.join("A1-fields.json")).unwrap()).unwrap();
    for value in [&mut wrapped_o,&mut wrapped_a]{let robot=field(value,"robot");let old=robot["value"].take();robot["value"]=json!({"kind":"newtype_struct","meta":{"name":"InsertedRobotPath"},"value":old});}
    assert!(unequal(&wrapped_o,&wrapped_a,&obs(1),&obs(2)),"new ancestor path must not inherit whitelist");drop(wrapped_o);drop(wrapped_a);
    let public:Value=serde_json::from_slice(&std::fs::read(folder.join("O-public.json")).unwrap()).unwrap();
    let observational:Value=serde_json::from_slice(&std::fs::read(folder.join("O-observational.json")).unwrap()).unwrap();
    let proxy=CapturedObservations{public:&public,observational:&observational};
    let mut geometry=original.clone();let shape_i=geometry["values"].as_array().unwrap().iter().position(|v|v[0]=="shape").unwrap();
    let pointer=first_f32_pointer(&geometry["values"][shape_i][1],&format!("/values/{shape_i}/1")).unwrap();
    let old_hex=geometry.pointer(&pointer).unwrap().as_str().unwrap().to_owned();let new_hex=format!("{:08x}",u32::from_str_radix(&old_hex,16).unwrap()^1);
    *geometry.pointer_mut(&pointer).unwrap()=json!(new_hex);e.encode(&Replay(&geometry),&proxy).unwrap();
    assert_ne!(e.bytes(),baseline.as_ref().unwrap().as_slice(),"static geometry must not be omitted");
    let mut encoded=Vec::new();delta::write_delta(&mut encoded,baseline.as_ref().unwrap(),e.bytes()).unwrap();
    assert_eq!(delta::apply_delta(baseline.as_ref().unwrap(),&encoded).unwrap(),e.bytes());
    datafile("static-geometry-bit-before.bytes",baseline.as_ref().unwrap());datafile("static-geometry-bit-after.bytes",e.bytes());datafile("static-geometry-bit.delta",&encoded);
    datafile("static-geometry-bit-mutated.view",e.bytes());datafile("static-geometry-bit-mutated.order",e.order_bytes());
    let mut sequence=Vec::new();delta::write_delta(&mut sequence,&[],baseline.as_ref().unwrap()).unwrap();
    delta::write_delta(&mut sequence,baseline.as_ref().unwrap(),e.bytes()).unwrap();delta::write_delta(&mut sequence,e.bytes(),baseline.as_ref().unwrap()).unwrap();
    datafile("three-record-pure-comparison.delta",&sequence);
    artifact("static-geometry-bit-mutation.json",&json!({"ordinary_JSON_only":true,"pointer":pointer,"before":old_hex,"after":new_hex,"rejected":true,"lossless_delta_reconstruction":true}));drop(geometry);
    let mut modified_type=original.clone();visit(&mut modified_type,&mut |n|{if n["kind"]=="struct"&&n["meta"]["name"]=="SubDetector"{n["meta"]["name"]=json!("UnprovedSubDetector");}});
    assert!(e.encode(&Replay(&modified_type),&obs(1)).is_err(),"matching outermap names must NOT whitelist new value types");
    artifact("existing-json-replay-controls.json",&json!({"cases":results,"all5_exact_view_bytes_equal":true,
        "fresh_field_rejected":true,"fresh_ancestor_path_rejected":true,"new_map_value_type_rejected":true,
        "static_geometry_bit_rejected_without_omission":true,"exact_real_view_and_order_deltas_reconstructed":true,"world_constructions_deserializations_steps":0,
        "numeric_factory_projection_map_lu_calls":0,"benchmark_is_not_World_throughput":true}));
}
