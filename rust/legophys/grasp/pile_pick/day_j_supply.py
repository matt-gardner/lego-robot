"""Prepare refill candidates independently of the running physics process. No recordings or quota."""
import json,math,os
from pathlib import Path
import numpy as np
import shard_c_collect as c
from h_pick_clearance import select_base
read=lambda p: json.loads(p.read_text())
day=c.OUT.parent;out=day.parent;v=read(out/'validation-next20-20261218/manifest.json');held={1720,1740,*v['excluded_from_training_seeds'],*(r['seed'] for r in v['entries'])}; hist=[read(f) for f in (day/'H').glob('H-*/manifest.json')]; rows=[]
extended=os.environ.get('J_REFILL_SET')=='extended'
if extended:hist += [read(f) for f in c.OUT.glob('J*/manifest.json')]
for m in hist:
 if m.get('command')!='place' or not m.get('original_behavior_pass') or m['seed'] in held:continue
 p=Path(m['pile']);s=m['seed'];i=m['target_index'];a=read(p.parents[1]/'accepted.json');assert len(a['gates'])==4 and m['accepted_record'] in a['accepted'] and c.sha(p/'world.snapshot')==m['snapshot_sha256']
 pj,P,texts=c.load(p);wp=c.p.world_points(P,[c.p.shape_points(t) for t in texts]);ctr=(wp[i].max(0)+wp[i].min(0))[:2]/2;v=ctr-np.vstack(wp)[:,:2].mean(0);yaw=math.pi-math.atan2(v[1],v[0]);
 for rad in ((.235,.195,.245,.21,.22,.20,.23) if extended else (.225,.205)):
  pre=select_base(P,texts,i,ctr,yaw,rad,c.ROB,.3)
  if not pre['found']:continue
  # Same pile and brick but a materially different arm-to-pile reset, never an old recording.
  a=math.radians(pre['yaw_deg']);R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]);pos=R@ctr+pre['off'];dist=[]
  for old in hist:
   if old['seed']!=s or old['target_index']!=i or not old.get('rigid_transform'):continue
   tr=old['rigid_transform'];theta=math.radians(float(tr['PILE_YAW_DEG']));rr=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]]);xy=rr@ctr+np.array([float(tr['OFFX']),float(tr['OFFY'])]);dist.append(float(np.linalg.norm(xy-pos)))
  if dist and min(dist)>=.005:rows.append(dict(seed=s,target=i,target_part=m['target_part'],radius_m=rad,historical_min_target_reset_delta_m=min(dist),preflight=pre,prior_id=m['id'],source_pool=m['pile'],snapshot_sha256=m['snapshot_sha256'],physics_ticks=0))
  if rows:c.save(c.OUT/('refill_extended.json' if extended else 'refill_candidates.json'),dict(plans=rows,recordings=0,qualification='preflight_only'))
print('prepared',len(rows))
