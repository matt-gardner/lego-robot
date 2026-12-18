"""One exclusive PLACE worker; prefer held parts already close to upright."""
import json,sys,time,subprocess,os,traceback
from shard_b_collect import c
import numpy as np
while time.time()<c.cutoff:
 try:
  todo=[]
  for f in c.OUT.glob('B-*-grasp/manifest.json'):
   m=json.loads(f.read_text());src=f.parent;row=c.OUT/(src.name+'-place'); log=c.OUT/('.'+row.name+'.log');
   if not m.get('original_behavior_pass') or row.exists() or log.exists():continue
   with np.load(src/'episode.npz') as d:
    r=json.loads(str(d['result']));t=int(d['target']);q=d['bodies'][-1,t,3:]; near_up=np.max(np.abs(c.p.quat_rot(q)[2]));
    if not r.get('grasp_pass'):continue
    todo.append((1-near_up,m['coverage']['pile_count'],src,row,log))
  if not todo:time.sleep(12);continue
  _,_,src,row,log=min(todo); print('PLACE from',src.name,flush=True);rc=c.calls(['shard_b_grasp_first.py',src,row],dict(os.environ),log,3000)
  if row.exists():
   log.rename(row/'grasp_first_generation.log');f=row/'manifest.json';m=json.loads(f.read_text());
   if m['status']=='generating' and rc!=0:m.update(status='generation_failed',generation_rc=rc,failure_reason='held_prefix_failed_or_timeout');c.save(f,m)
 except Exception:traceback.print_exc();time.sleep(6)
