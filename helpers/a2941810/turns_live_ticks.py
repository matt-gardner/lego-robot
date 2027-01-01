"""The windows of rows stored without their tick (N ... groups of older rounds): the picture whose coming orders are the stored ones. Corrects mix-live/keys.json."""
import json, sys, numpy as np
from collections import Counter
import turns_live as t
import lie_probe as l
from so101.sft_view import SftView
C=t.C/t.DEST/'sft'; view=SftView(C/'revisions'/json.loads((C/'CURRENT.json').read_text())['revision'])
from so101.control_model.rolling_resident import Snapshot
snap=Snapshot(C); by={}
for key,v in snap.data.items(): by.setdefault(snap.segments[v[2]][0]['recording_id'],{})[int(key.rsplit(':',1)[1])]=key
of={row['trajectory'].split('/')[1]:rid for rid,row in view.report['recordings'].items()}
every,keys,why=t.rows(),json.loads((t.POOL/'keys.json').read_text()),Counter()
for n,r in every.items():
    if 'tick' in r or not r['group'].startswith('N') or str(n) not in keys: continue
    rid=of[r['id'].split('/')[-1]]; tr=view.trajectory(view.report['recordings'][rid]['trajectory']); ticks=np.asarray(tr.observation_ticks); best=[]
    for frame,key in by[rid].items():
        found=l.needed(tr,int(ticks[frame]))
        if found is not None: best.append((float(np.abs(np.asarray(found[1])-r['wanted']).max()+np.abs(np.asarray(found[2])-r['applied']).max()),key))
    best.sort()
    if best and best[0][0]<1e-6: keys[str(n)]=best[0][1]; why['found']+=1
    else: keys.pop(str(n)); why['not found']+=1
(t.POOL/'keys.json').write_text(json.dumps(keys)); print('corrected',dict(why),'windows live now',len(keys),'of',len(every))
