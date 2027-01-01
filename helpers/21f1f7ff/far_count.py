"""Single grasp lessons alive with the piece 28 cm or farther from the robot. usage: far_count.py"""
import json,math,sys,collections
from pathlib import Path
import numpy as np
E=Path('/mnt/data/lego-planner-takeover'); rd=lambda p:[json.loads(l) for l in open(p)]
gone={r.get('trajectory') for r in rd(E/'loop/withdrawn.jsonl')}; out=E/'work/sight-sets/away-all.jsonl'
known={r['trajectory']:r for r in rd(out)} if out.exists() else {}
T=collections.defaultdict(list)
for r in rd(E/'loop/answered.jsonl'):
    k=r['trajectory']
    if k in gone or r['command']!='grasp': continue
    if k not in known:
        f=E/'loop/answered/trajectories'/k; d=json.loads((f/'trajectory.json').read_text())
        with np.load(f/'motion.npz') as m: p=m['body_poses_xyz_wxyz'][int(np.searchsorted(m['time_s'],d['correction']['decision_tick']*.002-1e-6)),r['target'],:3]
        known[k]=dict(trajectory=k,away_mm=round(math.hypot(*map(float,p[:2]))*1e3),kind=r['kind'],source=r['source'],made_at=r['made_at'])
    T['distance sets' if r.get('line') else r['source']+' single'].append(known[k]['away_mm'])
out.write_text(''.join(json.dumps(r)+'\n' for r in known.values()))
for k,v in T.items(): v=np.array(v); print(k,len(v),'median mm',int(np.median(v)),'from 280',int((v>=280).sum()),'from 300',int((v>=300).sum()),'from 330',int((v>=330).sum()))
