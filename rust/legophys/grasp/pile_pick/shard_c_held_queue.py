"""One grasp-first PLACE worker, independent output per retained secure source; no duplicate source or arbitrary-XY assignment."""
import collections,datetime,json,os,subprocess,sys,time,traceback
from shard_c_collect import OUT,HERE,cutoff,save
while time.time()<cutoff:
 secure=[];used=set();allrows=[]
 for f in OUT.glob('C-*/manifest.json'):
  m=json.loads(f.read_text());row=f.parent
  if m.get('secure_grasp_prefix'):used.add(m['secure_grasp_prefix']);allrows.append((row,m))
  if m.get('original_behavior_pass') and m['command']=='grasp' and m.get('recording'):secure.append((row,m))
 def key(entry):
  d,m=entry; num=m['coverage']['pile_count'];part=m['target_part'];return (0 if part.startswith(('300','301','3622')) else 1, num, d.name)
 todo=sorted((x for x in secure if x[0].name not in used),key=key)
 if not todo:time.sleep(25);continue
 src,m=todo[0];tag=src.name.removeprefix('C-').removesuffix('-grasp');row=OUT/f'C-held-{tag}-place';log=OUT/f'.{row.name}.worker.log'
 if row.exists() or log.exists():time.sleep(8);continue
 print(row.name,'from',src.name,flush=True)
 with log.open('x') as out:
  try:rc=subprocess.run([sys.executable,'-u',str(HERE/'shard_c_grasp_first.py'),str(src),str(row)],cwd=HERE,env=os.environ,stdout=out,stderr=subprocess.STDOUT,timeout=2400).returncode
  except subprocess.TimeoutExpired:rc=124
 if row.exists():
  log.rename(row/'grasp_first_generation.log');f=row/'manifest.json'
  if f.exists():
   m1=json.loads(f.read_text());
   if m1.get('status')=='generating' and rc!=0:m1.update(status='generation_failed',generation_rc=rc,failure_reason='grasp_first_timeout' if rc==124 else 'grasp_first_execution_error');save(f,m1)
