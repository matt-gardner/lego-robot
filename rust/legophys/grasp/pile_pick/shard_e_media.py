"""One CPU visual/post lane: render the packet only once, motion before export."""
import time,os,traceback
from shard_b_post import c,O,stage,read,jaw_audit
while time.time()<c.cutoff+3600:
 todo=[]
 for f in O.glob('E-*/manifest.json'):
  m=read(f);d=f.parent
  if m.get('recording') and not (d/'inputs.done.json').exists():todo.append((not m['original_behavior_pass'],m['started_utc'],d,m))
 if not todo:time.sleep(8);continue
 _,_,d,m=min(todo);print(d.name,flush=True)
 try:
  if not (d/'motion.done.json').exists():
   rc=c.calls(['s1750_motion.py',d/'episode.npz'],dict(os.environ,**m['env']),d/'motion.log',300);c.save(d/'motion.done.json',dict(motion=rc));
   if m['command'] in ('grasp','place'):jaw_audit(d)
  for k in ('reference','inputs'):stage(d,m,k)
 except Exception:traceback.print_exc();time.sleep(8)
