"""One generation lane. Never restart a row; diversify across seed sizes, commands, prior targets."""
import os,time,json,sys,subprocess,shutil,itertools
from shard_c_collect import *
assert sha(legophys._native.__file__)==ID['native_sha256'] and sha(ROB)==ID['robot_sha256'] and sha(ID['wheel'])==ID['wheel_sha256']
seeds=list(itertools.takewhile(lambda x:x[0]==0,jobs())); counts={}
for f in (OUT.parent/'C').glob('*/manifest.json'):
 m=json.loads(f.read_text()); n=m.get('coverage',{}).get('pile_count');
 if n:counts[m['seed']]=n
seeds.sort(key=lambda x:(counts.get(x[2],200),x[2])); n=len(seeds)
start_sequence=int(os.environ.get('F_SEQUENCE_START','0'));catalog={'basic':'fresh_basic_candidates.json','edge':'fresh_raised_edges.json'}[os.environ.get('F_QUEUE','basic')];selected=json.loads((OUT/catalog).read_text()) if (OUT/catalog).exists() else []
for i in range(start_sequence,1000):
 if time.time()>=cutoff or shutil.disk_usage(OUT).free<10*2**30:break
 cmd=('grasp','view','grasp','push','grasp','push')[i%6];epoch=i//n;_,j,seed,pile,entry,h,_,_=seeds[(i*5+epoch)%n];name=f'F-{i:03d}-{seed}-{cmd}';row=OUT/name
 target=None
 if cmd=='grasp' and selected:
  used={(m['seed'],m.get('target_index')) for f in OUT.glob('*/manifest.json') for m in [json.loads(f.read_text())]}
  fresh=next((x for x in selected if (x['seed'],x['target']) not in used),None)
  if fresh:
   _,j,seed,pile,entry,h,_,_=next(x for x in seeds if x[2]==fresh['seed']);target=fresh['target'];name=f'F-{i:03d}-{seed}-{cmd}';row=OUT/name
 if row.exists():continue
 one(epoch,j,seed,pile,entry,h,cmd,name,compact=cmd!='view',fixed_target=target);m=json.loads((row/'manifest.json').read_text());
 if cmd=='grasp' and m.get('original_behavior_pass') and time.time()<cutoff:
  dst=OUT/f'F-held-{i:03d}-{seed}-place';log=OUT/f'.{dst.name}.worker.log';rc=calls(['shard_c_grasp_first.py',row,dst],dict(os.environ),log,2400)
  if dst.exists():
   log.rename(dst/'generation.log');f=dst/'manifest.json';m=json.loads(f.read_text());
   if m['status']=='generating':m.update(status='generation_failed',generation_rc=rc);save(f,m)
