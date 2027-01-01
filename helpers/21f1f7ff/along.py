import json,sys,numpy as np
from collections import Counter,defaultdict
from pathlib import Path
E=Path('/mnt/data/lego-planner-takeover/')
def one(folder,piece):
    c=json.loads((folder/'trajectory.json').read_text())['correction']; t0=c['decision_tick']*.002
    with np.load(folder/'motion.npz') as m: t=m['time_s']; p=m['body_poses_xyz_wxyz'][...,:3].astype(float)
    a=int(np.searchsorted(t,t0-1e-6)); up=(p[-1,:,2]-p[a,:,2])*1e3; mv=np.linalg.norm(p[-1]-p[a],axis=1)*1e3; peak=(p[a:,:,2].max(0)-p[a,:,2])*1e3
    o=np.arange(len(up))!=piece; return float(up[piece]),float(up[o].max()),float(mv[o].max()),float(peak[o].max()),int((up[o]>20).sum())
if __name__=='__main__':
    given={r['line'] for r in map(json.loads,(E/'loop/answered.jsonl').open()) if r.get('line')}
    R=[json.loads(l) for l in (E/'work/sight-sets/good-sets.jsonl').open()]; out=[]; bad=0
    for r in R:
        f=Path(r['folder']); f=f if f.exists() else E/'loop/answered/trajectories'/r['trajectory']
        if not f.exists(): bad+=1; continue
        u=one(f,r['piece']); out.append(dict(trajectory=r['trajectory'],line=r['line'],place=r['place'],given=r['line'] in given,ordered_up=u[0],other_up=u[1],other_moved=u[2],other_peak=u[3],lifted_along=u[4]))
    (E/'work/sight-sets/along.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out))
    print(len(out),'missing',bad,'ordered up mm',np.percentile([x['ordered_up'] for x in out],[1,50,99]).round())
    for n,s in(('given',[x for x in out if x['given']]),('not given',[x for x in out if not x['given']])): print(n,len(s),{f'other ends >{k} mm up':sum(x['other_up']>k for x in s) for k in(5,10,20,30)},'moved >20',sum(x['other_moved']>20 for x in s),'sets with any >20 up',len({x['line'] for x in s if x['other_up']>20}))
    L=defaultdict(list)
    for x in out: L[x['line']].append(x['other_up']>20)
    print('sets: all along',sum(all(v) for v in L.values()),'some',sum(any(v) and not all(v) for v in L.values()),'none',sum(not any(v) for v in L.values()))
