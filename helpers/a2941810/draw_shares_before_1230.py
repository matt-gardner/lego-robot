import json,os,sys
from collections import Counter
from pathlib import Path
sys.path[:0]=[os.environ['CODES']+'/code-closing/src']
from so101.corrections import CorrectionWindows
from so101.control_model.rolling_resident import Snapshot
s=Snapshot(Path(os.environ['LEGO_ROOT'])/f'data/corrections/round-{sys.argv[1]}/sft'); E=s.view.report['corrections']; print('open',flush=True)
w=CorrectionWindows(s,2,.5,2,None,0,float(os.environ.get('NEWEST',.7)),None,None); n=Counter(); each=Counter(); down=Counter(); sets=Counter()
for i in range(100):
    for k in w.draw(32):
        rid=s.segments[s.data[k][2]][0]['recording_id']; sets[str(E[rid].get('newest') or 'older')]+=1; down[rid]+=E[rid].get('newest')=='rl1-down'; x=str(E[rid].get('newest') or 'older'); x=x if x.startswith('rl1') else 'older'
        n[x,s.view.report['recordings'][rid]['command']]+=1
        if x=='rl1-rest': each[rid]+=1
print('of 3200 windows (5 cycles):',dict(n)); print('by set, of 32 a step',{k:round(v/100,2) for k,v in sets.most_common()}); print('way down: how often each in 100 steps',sorted(Counter(v for v in down.values() if v).items()))
print('rest: each',sorted(each.values()))
