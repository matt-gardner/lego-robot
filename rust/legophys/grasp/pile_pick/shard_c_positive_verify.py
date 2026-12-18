"""One extra bounded CPU worker: prioritize edge/compact and diverse successful outcomes.
Complement FIFO/coverage replay; per-input lock in s1750_verify prevents duplicate execution.
"""
import json,os,time
from shard_c_collect import OUT,calls,cutoff,save
while time.time()<cutoff:
 todo=[]
 for f in OUT.glob('C-*/manifest.json'):
  m=json.loads(f.read_text());row=f.parent
  if not m.get('original_behavior_pass') or m['command']=='view' or not m.get('recording'):continue
  if (row/'episode.verify.json').exists() or (row/'verify.log').exists() or (row/'priority-verify.log').exists():continue
  todo.append((0 if row.name=='C-edge-1794-grasp' else 1 if row.name.startswith(('C-edge','C-compact')) else 2,row.name,row,m))
 if not todo:time.sleep(20);continue
 _,_,row,m=min(todo);env=dict(os.environ,**m['env']);print(row.name,flush=True);rc=calls(['s1750_verify.py',row/'episode.npz'],env,row/'priority-verify.log',2700);save(row/'priority-verify.done.json',dict(verify=rc))
