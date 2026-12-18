"""One targeted PLACE lane on accepted piles without a previous PLACE, shortest small-pile runtimes first."""
import json,time,traceback
from shard_c_collect import OUT,jobs,one,cutoff,ID,ROB,sha
import legophys
assert sha(legophys._native.__file__)==ID['native_sha256'] and sha(ROB)==ID['robot_sha256'] and sha(ID['wheel'])==ID['wheel_sha256'];ss=[]
for job in jobs():
 if job[0]>0:break
 ss.append((len(json.loads((job[3]/'pile.json').read_text())['plan']),job))
for j,(_,job) in enumerate(sorted(ss,key=lambda kv:kv[0])):
 if time.time()>cutoff:break
 _,_,seed,pile,entry,h,_,_=job
 if any(OUT.glob(f'C-*-{seed}-place')):continue
 try:one(0,j,seed,pile,entry,h,'place',f'C-upright-{seed}-place',compact='upright')
 except Exception:traceback.print_exc()
