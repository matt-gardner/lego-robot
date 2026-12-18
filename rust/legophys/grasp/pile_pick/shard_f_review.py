"""One bounded post lane: render actual imagery once, verify exact replay, drain already-recorded episodes."""
import json,time,shutil,traceback
from shard_c_post import OUT,status,stage,cutoff
while time.time()<cutoff:
 status(); jobs=[];active=False
 for f in OUT.glob('F-*/manifest.json'):
  m=json.loads(f.read_text());row=f.parent
  if m['status']=='generating':active=True
  if m.get('recording'):
   for k in ('reference','inputs','verify'):
    if not (row/f'{k}.done.json').exists():jobs.append((not m['original_behavior_pass'],m['started_utc'],row,m,k));break
 if not jobs and not active and time.time()>=cutoff:break
 if jobs and shutil.disk_usage(OUT).free>8*2**30:
  _,_,d,m,k=min(jobs)
  if time.time()>=cutoff:break
  print(k,d.name,flush=True);stage(d,m,k)
 else:time.sleep(10)
