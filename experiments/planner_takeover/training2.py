"""As training.py, but: does any recording stand still off its own approach line (through the grasp along the hand's axis) and then come onto it?"""
import sys,json,multiprocessing as mp
sys.path.insert(0,'/tmp/planner')
import numpy as np
import training as t0
from training import *
def two(path):
    try:
        t=t0.load(path);ph=t['phase'];q=t['joint_positions_rad'];time=t['time_s'];a=np.flatnonzero(ph=='approach')[0];z=np.flatnonzero(ph=='close')[0]
        S=np.array([t0.arm.site(x) for x in q[a:z+1:3]]);T=time[a:z+1:3]-time[a];end=S[-1];axis=t0.P.rotation(end[3:])[:,2];tilt=float(np.degrees(np.arccos(min(1,abs(axis[2])))))
        d=S[:,:3]-end[:3];off=np.linalg.norm(d-np.outer(d@axis,axis),axis=1)*1e3;v=np.linalg.norm(np.gradient(S[:,:3],axis=0),axis=1)/np.gradient(T)*1e3
        p=end[:2]/np.linalg.norm(end[:2]);short=-(d[:,:2]@p)*1e3
        still=(v<40)&(d[:,2]<.1)&(T>1)
        return dict(tilt=tilt,off_when_slow=float(off[still].max(initial=0)),short_when_slow=float(short[still].max(initial=0)))
    except Exception as e: return None
if __name__=='__main__':
    from collect_trajectories import reserved_piles
    names,hashes=reserved_piles(D);todo=[]
    for f in sorted((D/'trajectories').glob('pile_*/traj_*/trajectory.json')):
        d=json.loads(f.read_bytes())
        if d['command']['phrase'] in('grasp','place') and d['success'] and not d['sft_exclusion'] and d['pile_id'] not in names and d['pile_sha256'] not in hashes: todo.append(f.parent)
    with mp.get_context('spawn').Pool(4,t0.setup) as pool: out=[r for r in pool.imap_unordered(two,todo,16) if r]
    o=np.array([r['off_when_slow'] for r in out]);s=np.array([r['short_when_slow'] for r in out]);t=np.array([r['tilt'] for r in out])
    print(len(out),'off own line when slow: p50 95 99 max',np.percentile(o,[50,95,99,100]).round(1),'>5mm',(o>5).sum(),'>10mm',(o>10).sum());print('short>10 when slow',(s>10).sum(),'of these tilt>8deg',((s>10)&(t>8)).sum(),'and on own line within 5mm',((s>10)&(o<5)).sum())
