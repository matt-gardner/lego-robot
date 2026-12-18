"""Freeze an append-only, rehashed inventory of the current G shard. No episode relabeling."""
from collect import *
from lane import read

def main():
 p=read(root/'progress.json');assert time.time()>=cut and all(x['status'] not in ('planning_held','generating') and (x['status']!='recorded' or all((root/x['id']/n).is_file() for n in ('images.json','check.json'))) for x in p['attempt_manifests']),'freeze only after cutoff and generation/check/export drain';stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');dest=root/'checkpoints'/stamp;dest.mkdir(parents=True,exist_ok=False);manifest=dest/'index.jsonl'
 cutfile=root/'generation_cutoff_receipt.json';snap=read(cutfile);snap_rows={x['id']:x for x in snap['attempt_starts']};assert snap['all_started_by_cutoff'] and set(snap_rows)=={x['id'] for x in p['attempt_manifests']};drained={'check':[],'images':[],'generation':[]};pending={'check':[],'images':[]}
 with manifest.open('x') as out:
  for row in p['attempt_manifests']:
   d=root/row['id'];m=read(d/'manifest.json');assert m['split_group']==row['split_group'];artifacts={x.name:{'bytes':x.stat().st_size,'sha256':sha(x)} for x in sorted(d.iterdir()) if x.is_file() and not x.name.endswith('.tmp')};im=read(d/'images.json');
   if 'recording_sha256' in m:assert m['recording_sha256']==artifacts['episode.npz']['sha256']
   for name,h in im.get('assets',{}).items():assert h==artifacts[name]['sha256']
   if row['grounded']:assert 'public_command.json' in artifacts
   if row['causal_history']:assert {'causal_history.npz','pre_action_joints.npz','terminal_measured_state.npz'}<=set(artifacts)
   at=snap_rows[row['id']];stage_evidence={}
   for k in ('check','images'):
    receipt=read(d/(k+'.json'));phase=at[k+'_state'];finished=receipt.get('finished');after=bool(finished and datetime.datetime.fromisoformat(finished).timestamp()>cut);stage_evidence[k]=dict(at_cutoff=phase,completed_after_cutoff=after,final_receipt=receipt.get('stage_status') or ('completed' if finished else 'not_applicable'))
    if after:drained[k].append(row['id'])
    if receipt.get('stage_status')=='pending_at_cutoff':pending[k].append(row['id']);assert not finished
   if m.get('generation_ended') and datetime.datetime.fromisoformat(m['generation_ended']).timestamp()>cut:drained['generation'].append(row['id'])
   outcome=m.get('result',{});c=read(d/'check.json');entry=dict(**row,cutoff_and_drain=stage_evidence,split=m['split'],recording_sha256=m.get('recording_sha256'),applied_source_camera=m.get('source_camera_policy'),original_physically_placed=outcome.get('placed'),carry_outcome=m.get('held_outcome'),energy_flags=c.get('reasons'),public_command='public_command.json' if row['grounded'] else None,artifacts=artifacts,root=str(d));out.write(json.dumps(entry,separators=(',',':'),allow_nan=False)+'\n')
 save(dest/'receipt.json',dict(created=now(),source_progress_time=p['updated'],cutoff_receipt_sha256=sha(cutfile),cutoff_counts=snap['counts'],completed_after_cutoff=drained,explicit_pending=pending,counts=p['counts'],supplemental_behavior=p.get('supplemental_behavior',{}),place_pilot=p.get('place_pilot',{}),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),index_sha256=sha(manifest),verified_artifacts=True,scope='G inventory, no admission or training',rows=len(p['attempt_manifests'])));print(dest,sha(manifest))
if __name__=='__main__':main()
