"""Close unstarted verification/export jobs explicitly; do not interrupt active rows. Freeze per-attempt as-of evidence separately from later drain."""
from collect import *

def read(p):return json.loads(p.read_text()) if p.is_file() else {}
def claimed(d,kind):
 return any((d/f).exists() for f in (('motion.log','verify.log') if kind=='check' else ('aligned_controls.npz','camera.json','images.log')))
def mark_pending(d,kind):
 p=d/(kind+'.json');
 if p.exists() or claimed(d,kind):return
 # A receipt is how the original work queue excludes a claimed job. No pass or completion flags.
 tmp=d/(kind+'.cutoff_claim');save(tmp,dict(stage_status='pending_at_cutoff',stage=kind,reason='not started at generation cutoff; no evidence or pass inferred',reserved_at=now()))
 try:os.link(tmp,p)
 except FileExistsError:pass
 finally:tmp.unlink()
def reserve():
 for mfile in sorted(root.glob('G*/manifest.json')):
  m=read(mfile);d=mfile.parent
  if m['status'] in ('recorded','generating','planning_held'):
   for kind in ('check','images'):mark_pending(d,kind)
def asof(d,f):return f.is_file() and f.stat().st_mtime<=cut
def main():
 # Close new check enrollment one second before cutoff (bounded race margin); record precise reservation timestamp.
 while time.time()<cut-1:time.sleep(min(2.,cut-1-time.time()))
 reserve()
 while time.time()<cut:time.sleep(min(.05,cut-time.time()))
 reserve();p=root/'generation_cutoff_receipt.json';assert not p.exists();observed=now();starts=[];counts={c:dict(attempts=0,recordings=0,behavior_success=0,replay_energy_checked=0,bit_exact=0,input_exported=0,grounded=0,input_ready=0,pending_check=0,pending_images=0,active_check=0,active_images=0,distinct_seeds=[],behavior_success_seeds=[]) for c in ('view','grasp','place','push')};latest=read(root/'progress.json');lastrows={r['id']:r for r in latest['attempt_manifests']}
 for f in sorted(root.glob('G*/manifest.json')):
  d=f.parent;m=read(f);start=datetime.datetime.fromisoformat(m['started']).timestamp();files={x.name:{'bytes_at_snapshot':x.stat().st_size,'mtime':x.stat().st_mtime,'present_by_cutoff':asof(d,x)} for x in d.iterdir() if x.is_file() and '.tmp' not in x.name and not x.name.endswith('.cutoff_claim')};exists=lambda name:files.get(name,{}).get('present_by_cutoff',False);b=read(d/'behavior.json') if exists('behavior.json') else {};verified=read(d/'check.json') if exists('check.json') else {};im=read(d/'images.json') if exists('images.json') else {};recorded=bool(m.get('recording_sha256') and m.get('generation_ended') and datetime.datetime.fromisoformat(m['generation_ended']).timestamp()<=cut);bs=bool(b.get('behavior_success'))
  if bs and m['command']=='grasp':bs=bool(exists('terminal_hold_geometry_v2.json') and read(d/'terminal_hold_geometry_v2.json').get('passes'))
  def status(kind):
   x=verified if kind=='check' else im
   if x.get('stage_status')=='pending_at_cutoff':return 'pending_not_started'
   if x and x.get('finished') and datetime.datetime.fromisoformat(x['finished']).timestamp()<=cut:return 'finished' if not x.get('error') else 'finished_error'
   if any(exists(name) for name in (('motion.log','verify.log') if kind=='check' else ('aligned_controls.npz','camera.json','images.log'))):return 'in_progress'
   return 'pending_not_started' if recorded or m['status'] in ('generating','planning_held') else 'not_applicable'
  check=status('check');images=status('images');c=counts[m['command']];c['attempts']+=1;c['distinct_seeds'].append(m['seed']);row=dict(id=m['attempt_id'],seed=m['seed'],command=m['command'],start=m['started'],generation_status_at_cutoff=m['status'] if not m.get('generation_ended') or datetime.datetime.fromisoformat(m['generation_ended']).timestamp()<=cut else 'generating',manifest=str(f.relative_to(root)),at_or_before_cutoff=start<=cut,recordings=int(recorded),behavior_success=bs,replay_energy_checked=bool(verified.get('replay_energy_checked')),bit_exact=bool(verified.get('bit_exact')),input_exported=bool(im.get('actual_images')),grounded=exists('public_command.json'),input_ready=False,check_state=check,images_state=images,files=files);starts.append(row)
  for k in ('recordings','behavior_success','replay_energy_checked','bit_exact','input_exported','grounded'):c[k]+=int(row[k])
  if bs:c['behavior_success_seeds'].append(m['seed'])
  for k,state in [('check',check),('images',images)]:
   if state=='in_progress':c['active_'+k]+=1
   if state=='pending_not_started':c['pending_'+k]+=1
 for c in counts.values():
  for k in ('distinct_seeds','behavior_success_seeds'):c[k]=sorted(set(c[k]))
 receipt=dict(observed=observed,cutoff='2026-12-18T15:00:00Z',meaning='Exact cutoff evidence by receipt/file mtime and finished timestamps. One-second safety margin closes enrollment for unstarted stage work. Pending means not performed; in-progress may finish after cutoff. Final as-of snapshot and rehash separate.',all_started_by_cutoff=all(x['at_or_before_cutoff'] for x in starts),attempt_starts=starts,counts=counts,supplemental_behavior=read(root/'supplemental_behavior_index.json'));save(p,receipt);assert receipt['all_started_by_cutoff'];print(p,len(starts),flush=True)
if __name__=='__main__':main()
