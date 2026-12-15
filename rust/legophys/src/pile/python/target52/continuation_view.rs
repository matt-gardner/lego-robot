//! Lossless comparison VIEW only. Never a native snapshot/World loader.
//! Exact bytes decide equality; ONLY two typed map orders and scoped observerID
//! differ. Fixed arenas fail BEFORE bounds are exceeded. No physics calls.
use serde::ser::{self,Serialize,SerializeMap,SerializeSeq,SerializeStruct,SerializeStructVariant,SerializeTuple,SerializeTupleStruct,SerializeTupleVariant};
pub(super) const DATA_CAP:usize=15*1024*1024/2;
pub(super) const ORDER_CAP:usize=1024*1024;
const MAX_ENTRIES:usize=4096;
const MAX_CONTEXT:usize=128;
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(super) struct Error(pub &'static str);
impl std::fmt::Display for Error{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{f.write_str(self.0)}}
impl std::error::Error for Error{}
impl ser::Error for Error{fn custom<T:std::fmt::Display>(_:T)->Self{Self("serde custom error")}}
type Result<T>=std::result::Result<T,Error>;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Ctx{Struct(&'static str),Field(&'static str),Variant(&'static str,u32,&'static str),Newtype(&'static str),Index,MapKey,MapValue,MapValueOtherKeyType}
#[derive(Clone,Copy,Debug)]
struct Entry{start:usize,key_end:usize,end:usize}
#[derive(Clone,Copy,Debug,Default)]
pub(super) struct Stats{pub maps:usize,pub allowed_maps:usize,pub f32_bits:usize,pub f64_bits:usize,pub scalar_values:usize,pub max_context:usize,pub world_end:usize,pub observation_start:usize,pub world_f32_bits:usize,pub world_f64_bits:usize,pub world_maps:usize}
pub(super) struct Encoder{
    data:Vec<u8>,previous:Vec<u8>,pos:usize,previous_len:usize,
    order:Vec<u8>,previous_order:Vec<u8>,opos:usize,previous_order_len:usize,
    ctx:Vec<Ctx>,entries:Vec<Entry>,desired:Vec<usize>,current:Vec<usize>,white_active:bool,
    pub stats:Stats,pub observer_id:Option<u64>,pub previous_valid:bool,
}
impl Encoder{
    pub fn new()->Result<Self>{Self::with_caps(DATA_CAP,ORDER_CAP)}
    pub fn with_caps(data:usize,order:usize)->Result<Self>{
        if data>DATA_CAP||order>ORDER_CAP{return Err(Error("requested arena above frozen cap"));}
        fn arena(n:usize)->Result<Vec<u8>>{let mut b=Vec::new();b.try_reserve_exact(n).map_err(|_|Error("arena allocation failed"))?;b.resize(n,0);Ok(b)}
        let meta=MAX_ENTRIES*(std::mem::size_of::<Entry>()+2*std::mem::size_of::<usize>())+MAX_CONTEXT*std::mem::size_of::<Ctx>();
        if meta>1024*1024{return Err(Error("metadata above frozen 1MiB allowance"));}
        Ok(Self{data:arena(data)?,previous:arena(data)?,pos:0,previous_len:0,
            order:arena(order)?,previous_order:arena(order)?,opos:0,previous_order_len:0,
            ctx:Vec::with_capacity(MAX_CONTEXT),entries:Vec::with_capacity(MAX_ENTRIES),
            desired:Vec::with_capacity(MAX_ENTRIES),current:Vec::with_capacity(MAX_ENTRIES),white_active:false,
            stats:Stats::default(),observer_id:None,previous_valid:false})
    }
    fn put(&mut self,v:&[u8])->Result<()>{let end=self.pos.checked_add(v.len()).ok_or(Error("data length overflow"))?;
        let target=self.data.get_mut(self.pos..end).ok_or(Error("main arena cap"))?;target.copy_from_slice(v);self.pos=end;Ok(())}
    fn tag(&mut self,v:u8)->Result<()>{self.put(&[v])}
    fn u64(&mut self,v:u64)->Result<()>{self.put(&v.to_le_bytes())}
    fn text(&mut self,v:&str)->Result<()>{let n=u32::try_from(v.len()).map_err(|_|Error("metadata string too long"))?;self.put(&n.to_le_bytes())?;self.put(v.as_bytes())}
    fn order_put(&mut self,v:&[u8])->Result<()>{let end=self.opos.checked_add(v.len()).ok_or(Error("order length overflow"))?;
        let target=self.order.get_mut(self.opos..end).ok_or(Error("order arena cap"))?;target.copy_from_slice(v);self.opos=end;Ok(())}
    fn order_main_key(&mut self,start:usize,end:usize)->Result<()>{self.order_put(&((end-start)as u64).to_le_bytes())?;
        let end_order=self.opos.checked_add(end-start).ok_or(Error("order length overflow"))?;
        let target=self.order.get_mut(self.opos..end_order).ok_or(Error("order arena cap"))?;
        target.copy_from_slice(&self.data[start..end]);self.opos=end_order;Ok(())}
    fn push(&mut self,c:Ctx)->Result<()>{if self.ctx.len()==MAX_CONTEXT{return Err(Error("context cap"));}self.ctx.push(c);self.stats.max_context=self.stats.max_context.max(self.ctx.len());Ok(())}
    fn child<T:Serialize+?Sized>(&mut self,c:Ctx,v:&T)->Result<()>{self.push(c)?;let r=v.serialize(&mut *self);self.ctx.pop();r}
    fn allowed_map(&self)->Option<u32>{
        let c=&self.ctx;
        let tail=match c.as_slice(){
            [Ctx::Struct("World"),Ctx::Field("cache"),Ctx::MapValue,Ctx::Struct("Pair"),rest @ ..]=>rest,
            [Ctx::Struct("World"),Ctx::Field("robot"),Ctx::Struct("Robot"),Ctx::Field("cache"),Ctx::MapValue,Ctx::Struct("Cache"),rest @ ..]=>rest,
            _=>return None,
        };
        match tail{
            [Ctx::Field("workspace"),Ctx::Variant("TypedWorkspaceData",3,"CompositeShapeCompositeShapeContactManifoldsWorkspace"),Ctx::Struct("CompositeShapeCompositeShapeContactManifoldsWorkspace"),Ctx::Field("sub_detectors")]=>Some(3),
            [Ctx::Field("workspace"),Ctx::Variant("TypedWorkspaceData",4,"CompositeShapeShapeContactManifoldsWorkspace"),Ctx::Struct("CompositeShapeShapeContactManifoldsWorkspace"),Ctx::Field("sub_detectors")]=>Some(4),
            _=>None,
        }
    }
    fn observer_slot(&self)->bool{self.ctx.as_slice()==[Ctx::Struct("ContinuationObservations"),Ctx::Field("impulse_observer"),Ctx::Struct("ObserverInspection"),Ctx::Field("instance_id")]}
    pub fn encode<W:Serialize+?Sized,O:Serialize+?Sized>(&mut self,w:&W,o:&O)->Result<()>{
        self.pos=0;self.opos=0;self.ctx.clear();self.white_active=false;self.entries.clear();self.desired.clear();self.current.clear();self.observer_id=None;self.stats=Stats::default();
        self.put(b"LGCMPV1\0")?;self.u64(0)?;w.serialize(&mut *self)?;
        let len=(self.pos-16)as u64;self.data[8..16].copy_from_slice(&len.to_le_bytes());
        self.stats.world_end=self.pos;self.stats.observation_start=self.pos;
        self.stats.world_f32_bits=self.stats.f32_bits;self.stats.world_f64_bits=self.stats.f64_bits;self.stats.world_maps=self.stats.maps;
        o.serialize(&mut *self)?;if !self.ctx.is_empty(){return Err(Error("unbalanced serializer context"));}Ok(())
    }
    pub fn bytes(&self)->&[u8]{&self.data[..self.pos]}
    pub fn order_bytes(&self)->&[u8]{&self.order[..self.opos]}
    pub fn observations(&self)->&[u8]{&self.data[self.stats.observation_start..self.pos]}
    pub fn previous_bytes(&self)->&[u8]{&self.previous[..self.previous_len]}
    pub fn previous_order(&self)->&[u8]{&self.previous_order[..self.previous_order_len]}
    pub fn commit(&mut self){std::mem::swap(&mut self.data,&mut self.previous);std::mem::swap(&mut self.order,&mut self.previous_order);
        self.previous_len=self.pos;self.previous_order_len=self.opos;self.previous_valid=true;self.pos=0;self.opos=0;}
    fn finish_white(&mut self,start:usize,n:usize,kind:u32)->Result<()>{
        if self.entries.len()!=n{return Err(Error("map declared/actual length mismatch"));}
        for e in &self.entries{validate_entry(&self.data[e.start..e.key_end],&self.data[e.key_end..e.end],kind)?;}
        self.desired.extend(0..n);self.current.extend(0..n);
        let entries=&self.entries;let data=&self.data;
        self.desired.sort_unstable_by(|a,b|data[entries[*a].start..entries[*a].key_end].cmp(&data[entries[*b].start..entries[*b].key_end]));
        for pair in self.desired.windows(2){let a=entries[pair[0]];let b=entries[pair[1]];
            if data[a.start..a.key_end]==data[b.start..b.key_end]{return Err(Error("duplicate encoded allowed-map key"));}}
        let mut cursor=start;
        for i in 0..n{
            let wanted=self.desired[i];let j=(i..n).find(|j|self.current[*j]==wanted).unwrap();
            let prefix:usize=self.current[i..j].iter().map(|k|self.entries[*k].end-self.entries[*k].start).sum();
            let size=self.entries[wanted].end-self.entries[wanted].start;
            if j!=i{self.data[cursor..cursor+prefix+size].rotate_right(size);self.current[i..=j].rotate_right(1);}
            cursor+=size;
        }
        if cursor!=self.pos{return Err(Error("allowed map region length changed"));}
        self.entries.clear();self.current.clear();self.desired.clear();self.white_active=false;Ok(())
    }
}
// Confirm the exact source-proved KEY/VALUE types, not just a matching fieldname.
fn validate_entry(key:&[u8],value:&[u8],kind:u32)->Result<()>{
    struct Read<'a>{b:&'a[u8],i:usize}
    impl<'a> Read<'a>{
        fn take(&mut self,n:usize)->Result<&'a[u8]>{let end=self.i.checked_add(n).ok_or(Error("entry schema overflow"))?;
            let v=self.b.get(self.i..end).ok_or(Error("entry schema truncated"))?;self.i=end;Ok(v)}
        fn tag(&mut self,t:u8)->Result<()>{if self.take(1)?!=[t]{return Err(Error("unproved allowed-map entry type"));}Ok(())}
        fn count(&mut self,n:u64)->Result<()>{if self.take(8)?!=n.to_le_bytes(){return Err(Error("unproved allowed-map arity"));}Ok(())}
        fn text(&mut self,t:&str)->Result<()>{if self.take(4)?!=(t.len()as u32).to_le_bytes()||self.take(t.len())?!=t.as_bytes(){return Err(Error("unproved allowed-map field/type"));}Ok(())}
    }
    let mut k=Read{b:key,i:0};if kind==3{k.tag(24)?;k.count(2)?;k.tag(9)?;k.take(4)?;k.tag(9)?;k.take(4)?;}else if kind==4{k.tag(9)?;k.take(4)?;}else{return Err(Error("unknown map variant"));}
    if k.i!=key.len(){return Err(Error("extra allowed-map key fields"));}
    let mut v=Read{b:value,i:0};v.tag(28)?;v.text("SubDetector")?;v.count(2)?;
    v.text("manifold_id")?;v.tag(10)?;v.take(8)?;v.text("timestamp")?;v.tag(1)?;
    if !matches!(v.take(1)?,[0]|[1])||v.i!=value.len(){return Err(Error("extra allowed-map value fields"));}Ok(())
}
#[derive(Clone,Copy)]
enum Kind{Seq,Struct,Map{white:Option<u32>,n:usize,start:usize,key_start:Option<usize>,key_end:Option<usize>}}
pub(super) struct Compound<'a>{e:&'a mut Encoder,kind:Kind,count:usize,expected:usize}
impl Compound<'_>{
    fn element<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.e.child(Ctx::Index,v)?;self.count+=1;Ok(())}
    fn field<T:Serialize+?Sized>(&mut self,k:&'static str,v:&T)->Result<()>{self.e.text(k)?;self.e.child(Ctx::Field(k),v)?;self.count+=1;Ok(())}
    fn finish(self)->Result<()>{if self.count!=self.expected{return Err(Error("container declared/actual length mismatch"));}
        match self.kind{Kind::Struct=>{self.e.ctx.pop();},Kind::Map{white:Some(k),start,n,..}=>self.e.finish_white(start,n,k)?,_=>{}}Ok(())}
}
impl<'a> ser::Serializer for &'a mut Encoder{
    type Ok=();type Error=Error;type SerializeSeq=Compound<'a>;type SerializeTuple=Compound<'a>;
    type SerializeTupleStruct=Compound<'a>;type SerializeTupleVariant=Compound<'a>;type SerializeMap=Compound<'a>;
    type SerializeStruct=Compound<'a>;type SerializeStructVariant=Compound<'a>;
    fn is_human_readable(&self)->bool{false}
    fn serialize_bool(self,v:bool)->Result<()>{self.stats.scalar_values+=1;self.tag(1)?;self.tag(v as u8)}
    fn serialize_i8(self,v:i8)->Result<()>{self.stats.scalar_values+=1;self.tag(2)?;self.put(&v.to_le_bytes())}
    fn serialize_i16(self,v:i16)->Result<()>{self.stats.scalar_values+=1;self.tag(3)?;self.put(&v.to_le_bytes())}
    fn serialize_i32(self,v:i32)->Result<()>{self.stats.scalar_values+=1;self.tag(4)?;self.put(&v.to_le_bytes())}
    fn serialize_i64(self,v:i64)->Result<()>{self.stats.scalar_values+=1;self.tag(5)?;self.put(&v.to_le_bytes())}
    fn serialize_i128(self,v:i128)->Result<()>{self.stats.scalar_values+=1;self.tag(6)?;self.put(&v.to_le_bytes())}
    fn serialize_u8(self,v:u8)->Result<()>{self.stats.scalar_values+=1;self.tag(7)?;self.put(&v.to_le_bytes())}
    fn serialize_u16(self,v:u16)->Result<()>{self.stats.scalar_values+=1;self.tag(8)?;self.put(&v.to_le_bytes())}
    fn serialize_u32(self,v:u32)->Result<()>{self.stats.scalar_values+=1;self.tag(9)?;self.put(&v.to_le_bytes())}
    fn serialize_u64(self,v:u64)->Result<()>{self.stats.scalar_values+=1;if self.observer_slot(){if self.observer_id.replace(v).is_some(){return Err(Error("multiple observer identity exclusions"));}
        self.order_put(&[2])?;self.order_put(&v.to_le_bytes())?;return self.tag(31);}self.tag(10)?;self.put(&v.to_le_bytes())}
    fn serialize_u128(self,v:u128)->Result<()>{self.stats.scalar_values+=1;self.tag(11)?;self.put(&v.to_le_bytes())}
    fn serialize_f32(self,v:f32)->Result<()>{self.stats.scalar_values+=1;self.stats.f32_bits+=1;self.tag(12)?;self.put(&v.to_bits().to_le_bytes())}
    fn serialize_f64(self,v:f64)->Result<()>{self.stats.scalar_values+=1;self.stats.f64_bits+=1;self.tag(13)?;self.put(&v.to_bits().to_le_bytes())}
    fn serialize_char(self,v:char)->Result<()>{self.tag(14)?;self.put(&(v as u32).to_le_bytes())}
    fn serialize_str(self,v:&str)->Result<()>{self.tag(15)?;self.u64(v.len()as u64)?;self.put(v.as_bytes())}
    fn serialize_bytes(self,v:&[u8])->Result<()>{self.tag(16)?;self.u64(v.len()as u64)?;self.put(v)}
    fn serialize_none(self)->Result<()>{self.tag(17)}
    fn serialize_some<T:Serialize+?Sized>(self,v:&T)->Result<()>{self.tag(18)?;v.serialize(self)}
    fn serialize_unit(self)->Result<()>{self.tag(0)}
    fn serialize_unit_struct(self,n:&'static str)->Result<()>{self.tag(19)?;self.text(n)}
    fn serialize_unit_variant(self,n:&'static str,i:u32,v:&'static str)->Result<()>{self.tag(20)?;self.text(n)?;self.put(&i.to_le_bytes())?;self.text(v)}
    fn serialize_newtype_struct<T:Serialize+?Sized>(self,n:&'static str,v:&T)->Result<()>{self.tag(21)?;self.text(n)?;self.child(Ctx::Newtype(n),v)}
    fn serialize_newtype_variant<T:Serialize+?Sized>(self,n:&'static str,i:u32,name:&'static str,v:&T)->Result<()>{self.tag(22)?;self.text(n)?;self.put(&i.to_le_bytes())?;self.text(name)?;self.child(Ctx::Variant(n,i,name),v)}
    fn serialize_seq(self,len:Option<usize>)->Result<Compound<'a>>{let n=len.ok_or(Error("unknown sequence length"))?;self.tag(23)?;self.u64(n as u64)?;Ok(Compound{e:self,kind:Kind::Seq,count:0,expected:n})}
    fn serialize_tuple(self,n:usize)->Result<Compound<'a>>{self.tag(24)?;self.u64(n as u64)?;Ok(Compound{e:self,kind:Kind::Seq,count:0,expected:n})}
    fn serialize_tuple_struct(self,name:&'static str,n:usize)->Result<Compound<'a>>{self.tag(25)?;self.text(name)?;self.u64(n as u64)?;self.push(Ctx::Newtype(name))?;Ok(Compound{e:self,kind:Kind::Struct,count:0,expected:n})}
    fn serialize_tuple_variant(self,name:&'static str,i:u32,v:&'static str,n:usize)->Result<Compound<'a>>{self.tag(26)?;self.text(name)?;self.put(&i.to_le_bytes())?;self.text(v)?;self.u64(n as u64)?;self.push(Ctx::Variant(name,i,v))?;Ok(Compound{e:self,kind:Kind::Struct,count:0,expected:n})}
    fn serialize_map(self,len:Option<usize>)->Result<Compound<'a>>{let n=len.ok_or(Error("unknown map length"))?;
        if self.white_active{return Err(Error("new nested map inside allowed-map value"));}
        let white=self.allowed_map();if white.is_some()&&n>MAX_ENTRIES{return Err(Error("allowed-map metadata cap"));}
        let id=self.stats.maps;self.stats.maps+=1;self.tag(if white.is_some(){30}else{27})?;self.u64(id as u64)?;self.u64(n as u64)?;
        if let Some(k)=white{self.white_active=true;self.entries.clear();self.desired.clear();self.current.clear();self.stats.allowed_maps+=1;
            self.order_put(&[1])?;self.order_put(&(id as u64).to_le_bytes())?;self.order_put(&k.to_le_bytes())?;self.order_put(&(n as u64).to_le_bytes())?;}
        let start=self.pos;Ok(Compound{e:self,kind:Kind::Map{white,n,start,key_start:None,key_end:None},count:0,expected:n})}
    fn serialize_struct(self,name:&'static str,n:usize)->Result<Compound<'a>>{self.tag(28)?;self.text(name)?;self.u64(n as u64)?;self.push(Ctx::Struct(name))?;Ok(Compound{e:self,kind:Kind::Struct,count:0,expected:n})}
    fn serialize_struct_variant(self,name:&'static str,i:u32,v:&'static str,n:usize)->Result<Compound<'a>>{self.tag(29)?;self.text(name)?;self.put(&i.to_le_bytes())?;self.text(v)?;self.u64(n as u64)?;self.push(Ctx::Variant(name,i,v))?;Ok(Compound{e:self,kind:Kind::Struct,count:0,expected:n})}
}
impl SerializeSeq for Compound<'_>{type Ok=();type Error=Error;fn serialize_element<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<()>{self.finish()}}
impl SerializeTuple for Compound<'_>{type Ok=();type Error=Error;fn serialize_element<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<()>{self.finish()}}
impl SerializeTupleStruct for Compound<'_>{type Ok=();type Error=Error;fn serialize_field<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<()>{self.finish()}}
impl SerializeTupleVariant for Compound<'_>{type Ok=();type Error=Error;fn serialize_field<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{self.element(v)}fn end(self)->Result<()>{self.finish()}}
impl SerializeStruct for Compound<'_>{type Ok=();type Error=Error;fn serialize_field<T:Serialize+?Sized>(&mut self,k:&'static str,v:&T)->Result<()>{self.field(k,v)}fn end(self)->Result<()>{self.finish()}}
impl SerializeStructVariant for Compound<'_>{type Ok=();type Error=Error;fn serialize_field<T:Serialize+?Sized>(&mut self,k:&'static str,v:&T)->Result<()>{self.field(k,v)}fn end(self)->Result<()>{self.finish()}}
impl SerializeMap for Compound<'_>{type Ok=();type Error=Error;
    fn serialize_key<T:Serialize+?Sized>(&mut self,k:&T)->Result<()>{
        let Kind::Map{key_start,key_end,..}=&mut self.kind else{return Err(Error("not map"));};
        if key_start.is_some(){return Err(Error("map key without value"));}*key_start=Some(self.e.pos);
        self.e.child(Ctx::MapKey,k)?;*key_end=Some(self.e.pos);Ok(())}
    fn serialize_value<T:Serialize+?Sized>(&mut self,v:&T)->Result<()>{
        let Kind::Map{white,key_start,key_end,..}=&mut self.kind else{return Err(Error("not map"));};
        let start=key_start.take().ok_or(Error("map value without key"))?;let end_key=key_end.take().unwrap();
        let key=&self.e.data[start..end_key];
        let cache_pair_key=key.len()==27&&key[0]==24&&key[1..9]==2u64.to_le_bytes()&&key[9]==10&&key[18]==10;
        self.e.child(if cache_pair_key{Ctx::MapValue}else{Ctx::MapValueOtherKeyType},v)?;
        if white.is_some(){if self.e.entries.len()==MAX_ENTRIES{return Err(Error("allowed-map metadata cap"));}
            self.e.order_main_key(start,end_key)?;self.e.entries.push(Entry{start,key_end:end_key,end:self.e.pos});}
        self.count+=1;Ok(())}
    fn end(self)->Result<()>{self.finish()}}

pub(super) fn first_difference(a:&[u8],b:&[u8])->Option<usize>{
    a.iter().zip(b).position(|(a,b)|a!=b).or_else(||(a.len()!=b.len()).then_some(a.len().min(b.len())))
}
pub(super) fn fingerprint(bytes:&[u8])->u64{bytes.iter().fold(0xcbf29ce484222325u64,|h,b|(h^u64::from(*b)).wrapping_mul(0x100000001b3))}
