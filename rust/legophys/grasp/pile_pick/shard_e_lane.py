"""One generation lane, no prior-shard writes. Every output is a new cold reset."""
import json,sys,time,traceback,os
from shard_c_collect import ROOT,OUT,ID,ROB,sha,one,cutoff,calls,legophys
assert OUT.name=='E' and sha(ROB)==ID['robot_sha256'] and sha(ID['wheel'])==ID['wheel_sha256'] and sha(legophys._native.__file__)==ID['native_sha256']
f=ROOT/'batch_1710-1749/accepted.json';a=json.loads(f.read_text());assert len(a['gates'])==4
jobs=[]
for x in a['accepted']:
 p=f.parent/x['pile'];s=int(p.parent.name[5:]);assert 1710<=s<=1749
 if s in (1716,1723,1747):continue
 jobs.append((len(json.loads((p/'pile.json').read_text())['plan']),s,p,x))
for epoch in range(10):
 for j,(_,s,p,x) in enumerate(sorted(jobs)):
  if time.time()>=cutoff:sys.exit()
  cmd=('grasp','view','grasp','push','grasp')[(j+epoch)%5];name=f'E-{epoch:03d}-{s}-{cmd}';row=OUT/name
  try:
   one(epoch,j,s,p,x,sha(f),cmd,name,compact='upright' if cmd=='grasp' and epoch%2==0 else True)
   m=json.loads((row/'manifest.json').read_text());place=OUT/f'E-held{epoch:03d}-{s}-place'
   if cmd=='grasp' and m.get('original_behavior_pass') and not place.exists() and time.time()<cutoff:
    rc=calls(['shard_c_grasp_first.py',row,place],os.environ.copy(),row/'place_continuation.log',2700);print('PLACE',place,rc,flush=True)
  except Exception:traceback.print_exc()
