//! READONLY serde-sidecar inventory, NOT a snapshot serializer/loader/rewriter.
//! Match bincode's non-human-readable branch; retain every floatbit/map order.
use serde::ser::{self,Serialize,SerializeMap,SerializeSeq,SerializeStruct,SerializeStructVariant,SerializeTuple,SerializeTupleStruct,SerializeTupleVariant};
use serde_json::{json,Value};

#[derive(Debug)]
pub(super) struct Error(String);
impl std::fmt::Display for Error{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{f.write_str(&self.0)}}
impl std::error::Error for Error{}
impl ser::Error for Error{fn custom<T:std::fmt::Display>(v:T)->Self{Self(v.to_string())}}
type Result<T>=std::result::Result<T,Error>;
pub(super) fn capture<T:Serialize+?Sized>(v:&T)->Result<Value>{v.serialize(Capture)}
struct Capture;
struct Compound{kind:&'static str,meta:Value,values:Vec<Value>,key:Option<Value>}
impl Compound{
    fn new(kind:&'static str,meta:Value)->Self{Self{kind,meta,values:vec![],key:None}}
    fn element<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.values.push(capture(v)?);Ok(())}
    fn field<T:Serialize+?Sized>(&mut self,k:&str,v:&T)->Result<()>{self.values.push(json!([k,capture(v)?]));Ok(())}
    fn finish(self)->Result<Value>{if self.key.is_some(){return Err(Error("map key without value".into()));}
        Ok(json!({"kind":self.kind,"meta":self.meta,"values":self.values}))}
}
fn scalar(kind:&str,value:impl Into<Value>)->Result<Value>{Ok(json!({"kind":kind,"value":value.into()}))}
impl ser::Serializer for Capture{
    type Ok=Value;type Error=Error;
    type SerializeSeq=Compound;type SerializeTuple=Compound;type SerializeTupleStruct=Compound;
    type SerializeTupleVariant=Compound;type SerializeMap=Compound;type SerializeStruct=Compound;type SerializeStructVariant=Compound;
    fn is_human_readable(&self)->bool{false}
    fn serialize_bool(self,v:bool)->Result<Value>{scalar("bool",v)}
    fn serialize_i8(self,v:i8)->Result<Value>{scalar("i8",v.to_string())}
    fn serialize_i16(self,v:i16)->Result<Value>{scalar("i16",v.to_string())}
    fn serialize_i32(self,v:i32)->Result<Value>{scalar("i32",v.to_string())}
    fn serialize_i64(self,v:i64)->Result<Value>{scalar("i64",v.to_string())}
    fn serialize_i128(self,v:i128)->Result<Value>{scalar("i128",v.to_string())}
    fn serialize_u8(self,v:u8)->Result<Value>{scalar("u8",v.to_string())}
    fn serialize_u16(self,v:u16)->Result<Value>{scalar("u16",v.to_string())}
    fn serialize_u32(self,v:u32)->Result<Value>{scalar("u32",v.to_string())}
    fn serialize_u64(self,v:u64)->Result<Value>{scalar("u64",v.to_string())}
    fn serialize_u128(self,v:u128)->Result<Value>{scalar("u128",v.to_string())}
    fn serialize_f32(self,v:f32)->Result<Value>{scalar("f32_bits",format!("{:08x}",v.to_bits()))}
    fn serialize_f64(self,v:f64)->Result<Value>{scalar("f64_bits",format!("{:016x}",v.to_bits()))}
    fn serialize_char(self,v:char)->Result<Value>{scalar("char_u32",format!("{:08x}",v as u32))}
    fn serialize_str(self,v:&str)->Result<Value>{scalar("str",v)}
    fn serialize_bytes(self,v:&[u8])->Result<Value>{scalar("bytes_hex",v.iter().map(|b|format!("{b:02x}")).collect::<String>())}
    fn serialize_none(self)->Result<Value>{Ok(json!({"kind":"none"}))}
    fn serialize_some<T:Serialize+?Sized>(self,v:&T)->Result<Value>{Ok(json!({"kind":"some","value":capture(v)?}))}
    fn serialize_unit(self)->Result<Value>{Ok(json!({"kind":"unit"}))}
    fn serialize_unit_struct(self,name:&'static str)->Result<Value>{Ok(json!({"kind":"unit_struct","meta":{"name":name}}))}
    fn serialize_unit_variant(self,name:&'static str,index:u32,variant:&'static str)->Result<Value>{Ok(json!({"kind":"unit_variant","meta":{"name":name,"index":index,"variant":variant}}))}
    fn serialize_newtype_struct<T:Serialize+?Sized>(self,name:&'static str,v:&T)->Result<Value>{Ok(json!({"kind":"newtype_struct","meta":{"name":name},"value":capture(v)?}))}
    fn serialize_newtype_variant<T:Serialize+?Sized>(self,name:&'static str,index:u32,variant:&'static str,v:&T)->Result<Value>{Ok(json!({"kind":"newtype_variant","meta":{"name":name,"index":index,"variant":variant},"value":capture(v)?}))}
    fn serialize_seq(self,len:Option<usize>)->Result<Compound>{Ok(Compound::new("seq",json!({"len":len})))}
    fn serialize_tuple(self,len:usize)->Result<Compound>{Ok(Compound::new("tuple",json!({"len":len})))}
    fn serialize_tuple_struct(self,name:&'static str,len:usize)->Result<Compound>{Ok(Compound::new("tuple_struct",json!({"name":name,"len":len})))}
    fn serialize_tuple_variant(self,name:&'static str,index:u32,variant:&'static str,len:usize)->Result<Compound>{Ok(Compound::new("tuple_variant",json!({"name":name,"index":index,"variant":variant,"len":len})))}
    fn serialize_map(self,len:Option<usize>)->Result<Compound>{Ok(Compound::new("map",json!({"len":len})))}
    fn serialize_struct(self,name:&'static str,len:usize)->Result<Compound>{Ok(Compound::new("struct",json!({"name":name,"len":len})))}
    fn serialize_struct_variant(self,name:&'static str,index:u32,variant:&'static str,len:usize)->Result<Compound>{Ok(Compound::new("struct_variant",json!({"name":name,"index":index,"variant":variant,"len":len})))}
}
impl SerializeSeq for Compound{type Ok=Value;type Error=Error;
    fn serialize_element<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<Value>{self.finish()}}
impl SerializeTuple for Compound{type Ok=Value;type Error=Error;
    fn serialize_element<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<Value>{self.finish()}}
impl SerializeTupleStruct for Compound{type Ok=Value;type Error=Error;
    fn serialize_field<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<Value>{self.finish()}}
impl SerializeTupleVariant for Compound{type Ok=Value;type Error=Error;
    fn serialize_field<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<Value>{self.finish()}}
impl SerializeMap for Compound{type Ok=Value;type Error=Error;
    fn serialize_key<T:Serialize+?Sized>(&mut self,k:&T)->Result<()>{if self.key.is_some(){return Err(Error("two map keys without value".into()));}self.key=Some(capture(k)?);Ok(())}
    fn serialize_value<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{let key=self.key.take().ok_or_else(||Error("map value without key".into()))?;self.values.push(json!([key,capture(v)?]));Ok(())}
    fn end(self)->Result<Value>{self.finish()}}
impl SerializeStruct for Compound{type Ok=Value;type Error=Error;
    fn serialize_field<T:Serialize+?Sized>(&mut self,k:&'static str,v:&T)->Result<()>{self.field(k,v)}fn end(self)->Result<Value>{self.finish()}}
impl SerializeStructVariant for Compound{type Ok=Value;type Error=Error;
    fn serialize_field<T:Serialize+?Sized>(&mut self,k:&'static str,v:&T)->Result<()>{self.field(k,v)}fn end(self)->Result<Value>{self.finish()}}

#[test]
fn lossless_schema_controls(){
    for bits in [0u64,1,1u64<<63,0x7ff8_1234_5678_9abc,0x7ff0_0000_0000_0000]{
        let n=capture(&f64::from_bits(bits)).unwrap();assert_eq!(n["value"],format!("{bits:016x}"));
    }
    for bits in [0u32,1,1u32<<31,0x7fc1_2345]{let n=capture(&f32::from_bits(bits)).unwrap();assert_eq!(n["value"],format!("{bits:08x}"));}
    struct Ordered(Vec<(u32,f64)>);
    impl Serialize for Ordered{fn serialize<S:ser::Serializer>(&self,s:S)->std::result::Result<S::Ok,S::Error>{
        let mut map=s.serialize_map(Some(self.0.len()))?;for (k,v) in &self.0{map.serialize_entry(k,v)?;}map.end()}}
    let a=capture(&Ordered(vec![(2,-0.),(1,1.)])).unwrap();let b=capture(&Ordered(vec![(1,1.),(2,-0.)])).unwrap();
    assert_ne!(a,b);assert_eq!(a["values"][0][0]["value"],"2");assert_eq!(a["values"][0][1]["value"],"8000000000000000");
    struct Human;
    impl Serialize for Human{fn serialize<S:ser::Serializer>(&self,s:S)->std::result::Result<S::Ok,S::Error>{let human=s.is_human_readable();s.serialize_bool(human)}}
    assert_eq!(capture(&Human).unwrap()["value"],false);
    assert_ne!(capture(&vec![1u32,2]).unwrap(),capture(&vec![2u32,1]).unwrap());
}
