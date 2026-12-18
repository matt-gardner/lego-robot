"""Four finite compact-pile attempts on fresh C seeds. All settings frozen before action."""
import sys,time
from shard_c_collect import jobs,one,cutoff,ID,ROB,sha
import legophys
assert sha(legophys._native.__file__)==ID['native_sha256'] and sha(ROB)==ID['robot_sha256'] and sha(ID['wheel'])==ID['wheel_sha256']
# Sorted by urgency: genuinely new goals/seeds, not retries of a recorded task.
want=[(1830,'push'),(1838,'place'),(1859,'grasp'),(1864,'place')];sur={}
for job in jobs():
 if job[0]:break
 sur[job[2]]=job
for j,(seed,cmd) in enumerate(want):
 if time.time()>cutoff:break
 _,_,_,pile,entry,h,_,_=sur[seed];one(0,j,seed,pile,entry,h,cmd,f'C-compact-{seed}-{cmd}',compact=True)
