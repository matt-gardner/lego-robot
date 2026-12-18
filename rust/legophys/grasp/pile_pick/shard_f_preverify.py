"""One read-only exact replay at a time to drain acquisition backlog. No rendering, no admission, no physical generation."""
import os,time,json,shutil
from shard_c_collect import OUT,HERE,calls,save,cutoff
while time.time()<cutoff:
 if shutil.disk_usage(OUT).free<15*2**30 or os.getloadavg()[0]>18:time.sleep(30);continue
 pending=[];active=False
 for f in OUT.glob('F-*/manifest.json'):
  m=json.loads(f.read_text());row=f.parent;active|=m['status']=='generating'
  if not m.get('recording') or (row/'episode.verify.json').exists() or (row/'verify.done.json').exists() or (row/'preverify.log').exists():continue
  # Let the regular lane finish ongoing or failed verification, never restart an interrupted exact replay.
  if any(row.glob('verify*.log')):continue
  pending.append((0 if row.name=='F-214-1845-grasp' else 1 if m.get('original_behavior_pass') else 2,m['started_utc'],row,m))
 if not pending:
  if time.time()>cutoff and not active:break
  time.sleep(20);continue
 _,_,row,m=min(pending)
 if time.time()>=cutoff:break
 print('preverify',row.name,flush=True)
 # The canonical verifier holds a row-specific exclusive lock and reuses matching immutable receipts.
 rc=calls(['s1750_verify.py',row/'episode.npz'],dict(os.environ,**m['env']),row/'preverify.log',2700);save(row/'preverify.done.json',dict(rc=rc));
