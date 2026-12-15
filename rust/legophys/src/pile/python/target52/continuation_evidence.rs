//! Lossless byte deltas and fail-before-write evidence budgets. No physics.
use std::io::{self,Write};
use std::path::{Path,PathBuf};
pub(super) const TOTAL:u64=8*1024*1024*1024;
pub(super) const TERMINAL_RESERVE:u64=512*1024*1024;
pub(super) const MERGE_GAP:usize=16;
fn invalid(s:&str)->io::Error{io::Error::new(io::ErrorKind::InvalidData,s)}
fn spans(mut f:impl FnMut(usize,usize),old:&[u8],new:&[u8]){
    let mut i=0;
    while i<new.len(){
        while i<new.len()&&old.get(i)==Some(&new[i]){i+=1;}if i==new.len(){break;}
        let start=i;let mut end=i+1;i=end;
        loop{
            while i<new.len()&&old.get(i)==Some(&new[i])&&i-end<=MERGE_GAP{i+=1;}
            if i<new.len()&&i-end<=MERGE_GAP&&old.get(i)!=Some(&new[i]){end=i+1;i=end;}
            else{break;}
        }
        f(start,end);
        // Scan any long unchanged gap on the next outer iteration.
    }
}
pub(super) fn delta_size(old:&[u8],new:&[u8])->io::Result<u64>{
    let mut n=24u64;let mut bad=false;
    spans(|a,b|if let Some(v)=n.checked_add(16+(b-a)as u64){n=v}else{bad=true},old,new);
    if bad{Err(invalid("delta size overflow"))}else{Ok(n)}
}
pub(super) fn write_delta(mut w:impl Write,old:&[u8],new:&[u8])->io::Result<()>{
    let mut count=0u64;spans(|_,_|count+=1,old,new);
    w.write_all(&(old.len()as u64).to_le_bytes())?;w.write_all(&(new.len()as u64).to_le_bytes())?;w.write_all(&count.to_le_bytes())?;
    let mut result=Ok(());spans(|a,b|{if result.is_ok(){result=w.write_all(&(a as u64).to_le_bytes())
        .and_then(|_|w.write_all(&((b-a)as u64).to_le_bytes())).and_then(|_|w.write_all(&new[a..b]));}},old,new);result
}
pub(super) fn apply_delta(old:&[u8],encoded:&[u8])->io::Result<Vec<u8>>{
    fn u64_at(b:&[u8],i:&mut usize)->io::Result<u64>{let end=i.checked_add(8).ok_or_else(||invalid("delta index overflow"))?;
        let v=u64::from_le_bytes(b.get(*i..end).ok_or_else(||invalid("delta truncated"))?.try_into().unwrap());*i=end;Ok(v)}
    let mut i=0;let previous=u64_at(encoded,&mut i)?;let len=usize::try_from(u64_at(encoded,&mut i)?).map_err(|_|invalid("delta length overflow"))?;
    let count=u64_at(encoded,&mut i)?;if previous!=old.len()as u64||len>16*1024*1024{return Err(invalid("delta base/length cap"));}
    let mut out=old.to_vec();out.resize(len,0);let mut last=0;
    for _ in 0..count{let start=usize::try_from(u64_at(encoded,&mut i)?).map_err(|_|invalid("delta start overflow"))?;
        let n=usize::try_from(u64_at(encoded,&mut i)?).map_err(|_|invalid("delta span overflow"))?;
        let end=start.checked_add(n).ok_or_else(||invalid("delta range overflow"))?;let end_data=i.checked_add(n).ok_or_else(||invalid("delta data overflow"))?;
        if start<last||end>len{return Err(invalid("delta overlap/range"));}
        out[start..end].copy_from_slice(encoded.get(i..end_data).ok_or_else(||invalid("delta payload truncated"))?);i=end_data;last=end;
    }
    if i!=encoded.len(){return Err(invalid("delta trailing bytes"));}Ok(out)
}
#[derive(Debug)]
pub(super) struct Budget{pub used:u64,pub cap:u64,pub reserve:u64}
impl Budget{
    pub fn new(cap:u64,reserve:u64)->io::Result<Self>{if reserve>cap{return Err(invalid("reserve above cap"));}Ok(Self{used:0,cap,reserve})}
    pub fn can_fit(&self,n:u64,terminal:bool)->bool{self.used.checked_add(n).is_some_and(|end|end<=if terminal{self.cap}else{self.cap-self.reserve})}
    pub fn reserve(&mut self,n:u64,terminal:bool)->io::Result<()>{let end=self.used.checked_add(n).ok_or_else(||invalid("evidence overflow"))?;
        let ceiling=if terminal{self.cap}else{self.cap-self.reserve};if end>ceiling{return Err(io::Error::new(io::ErrorKind::OutOfMemory,"evidence cap/reserve"));}
        self.used=end;Ok(())}
}
pub(super) const SUMMARY_RESERVE:u64=1024*1024;
pub(super) fn reserve_capture(b:&mut Budget,n:u64,terminal:bool)->io::Result<()>{
    if terminal&&!b.used.checked_add(n).is_some_and(|end|end<=b.cap.saturating_sub(SUMMARY_RESERVE)){return Err(invalid("terminal capture would consume final summary reserve"));}
    b.reserve(n,terminal)
}
pub(super) struct Evidence{pub root:PathBuf,pub budget:Budget}
impl Evidence{
    pub fn new(root:&Path)->io::Result<Self>{std::fs::create_dir(root)?;Ok(Self{root:root.to_owned(),budget:Budget::new(TOTAL,TERMINAL_RESERVE)?})}
    pub fn bytes(&mut self,name:&str,v:&[u8],terminal:bool)->io::Result<()>{reserve_capture(&mut self.budget,v.len()as u64,terminal)?;
        let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(self.root.join(name))?;f.write_all(v)}
    pub fn json(&mut self,name:&str,v:&serde_json::Value,terminal:bool)->io::Result<()>{
        let file=std::fs::OpenOptions::new().write(true).create_new(true).open(self.root.join(name))?;
        let mut writer=CheckedWriter{writer:std::io::BufWriter::new(file),budget:&mut self.budget,terminal,final_summary:false};
        serde_json::to_writer(&mut writer,v).map_err(|e|invalid(&e.to_string()))?;writer.write_all(b"\n")?;writer.flush()
    }
    pub fn final_json(&mut self,name:&str,v:&serde_json::Value)->io::Result<()>{
        let file=std::fs::OpenOptions::new().write(true).create_new(true).open(self.root.join(name))?;
        let mut writer=CheckedWriter{writer:std::io::BufWriter::new(file),budget:&mut self.budget,terminal:true,final_summary:true};
        serde_json::to_writer(&mut writer,v).map_err(|e|invalid(&e.to_string()))?;writer.write_all(b"\n")?;writer.flush()
    }
    pub fn append_parts(&mut self,name:&str,parts:&[&[u8]])->io::Result<()>{
        let n=parts.iter().try_fold(0u64,|sum,p|sum.checked_add(p.len()as u64).ok_or_else(||invalid("record size overflow")))?;
        self.budget.reserve(n,false)?;let mut f=std::fs::OpenOptions::new().append(true).create(true).open(self.root.join(name))?;
        for p in parts{f.write_all(p)?;}Ok(())
    }
    pub fn delta(&mut self,name:&str,old:&[u8],new:&[u8])->io::Result<()>{self.budget.reserve(delta_size(old,new)?,false)?;
        let file=std::fs::OpenOptions::new().append(true).create(true).open(self.root.join(name))?;
        let mut f=std::io::BufWriter::new(file);write_delta(&mut f,old,new)?;f.flush()}
}
pub(super) fn pure_writer_cap_checks()->io::Result<()>{
    let mut budget=Budget::new(64,16)?;let mut output=Vec::new();
    {let mut w=CheckedWriter{writer:&mut output,budget:&mut budget,terminal:false,final_summary:false};
        w.write_all(&[7;48])?;if w.write_all(&[8]).is_ok(){return Err(invalid("routine writer overran cap"));}}
    if output!=vec![7;48]||budget.used!=48{return Err(invalid("writer mutated before rejecting cap"));}
    let mut budget=Budget::new(4*SUMMARY_RESERVE,2*SUMMARY_RESERVE)?;budget.used=2*SUMMARY_RESERVE;let mut out=Vec::new();
    {let mut w=CheckedWriter{writer:&mut out,budget:&mut budget,terminal:true,final_summary:false};
        w.write_all(&vec![0;SUMMARY_RESERVE as usize])?;if w.write_all(&[1]).is_ok(){return Err(invalid("terminal writer consumed summary reserve"));}}
    if out.len()!=SUMMARY_RESERVE as usize||budget.used!=3*SUMMARY_RESERVE{return Err(invalid("terminal writer failed closed incorrectly"));}
    {let mut w=CheckedWriter{writer:&mut out,budget:&mut budget,terminal:true,final_summary:true};
        w.write_all(&vec![1;SUMMARY_RESERVE as usize])?;if w.write_all(&[2]).is_ok(){return Err(invalid("final summary writer overran total"));}}
    if out.len()!=2*SUMMARY_RESERVE as usize||budget.used!=budget.cap{return Err(invalid("final writer not lossless"));}Ok(())
}
struct CheckedWriter<'a,W>{writer:W,budget:&'a mut Budget,terminal:bool,final_summary:bool}
impl<W:Write> Write for CheckedWriter<'_,W>{
    fn write(&mut self,v:&[u8])->io::Result<usize>{if self.final_summary{self.budget.reserve(v.len()as u64,true)?;}else{reserve_capture(self.budget,v.len()as u64,self.terminal)?;}self.writer.write(v)}
    fn flush(&mut self)->io::Result<()>{self.writer.flush()}
}
