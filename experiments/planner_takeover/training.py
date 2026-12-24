"""Training recordings: reach of the piece, and hand minus piece along the reach, over time. Do any stand short and then move out?"""
import sys,json,collections,multiprocessing as mp
from pathlib import Path
sys.path[:0]=['/tmp/planner/code3/src','/tmp/planner/code3/scripts']
import numpy as np
D=Path('/mnt/dockyard/lego-robot-data/data')
def setup():
    global arm,P,load
    from so101 import arm_planner as P, demo_recorder
    from so101.trajectory_data import load_trajectory as load
    from collect_trajectories import ROBOT
    demo_recorder.engine(wheels=D/'engine');arm=P.Arm(str(D/'robot'/ROBOT))
def one(path):
    try:
        t=load(path);c=t.command;ph=t['phase'];time=t['time_s'];q=t['joint_positions_rad'];b=t['body_poses_xyz_wxyz'][:,c['target_index']]
        cl=P.surface_points(t.pile.part_bytes[c['target_index']]);p=P.box_centre(cl@P.rotation(b[0,3:]).T+b[0,:3])
        go=np.flatnonzero(ph=='approach');close=np.flatnonzero(ph=='close')
        if not len(go) or not len(close): return None
        a,z=go[0],close[0];S=np.array([arm.site(x)[:3] for x in q[a:z+1:3]]);T=time[a:z+1:3]-time[a]
        R=np.linalg.norm(p[:2]);d=S-p;rad=d[:,:2]@p[:2]/R;side=(p[0]*d[:,1]-p[1]*d[:,0])/R
        return dict(phrase=c['phrase'],reach=R*1e3,T=T.tolist(),rad=(rad*1e3).tolist(),side=(side*1e3).tolist(),up=(d[:,2]*1e3).tolist(),pile=t.doc['pile_id'],hand=(np.hypot(S[:,0],S[:,1])*1e3).tolist())
    except Exception as e: return dict(error=repr(e)[:100])
if __name__=='__main__':
    from collect_trajectories import reserved_piles
    names,hashes=reserved_piles(D);todo=[]
    for f in sorted((D/'trajectories').glob('pile_*/traj_*/trajectory.json')):
        d=json.loads(f.read_bytes())
        if d['command']['phrase'] in('grasp','place') and d['success'] and not d['sft_exclusion'] and d['pile_id'] not in names and d['pile_sha256'] not in hashes: todo.append(f.parent)
    print(len(todo),'recordings')
    with mp.get_context('spawn').Pool(4,setup) as pool: out=[r for r in pool.imap_unordered(one,todo,16) if r]
    print(collections.Counter(r.get('error') for r in out)); json.dump([r for r in out if 'error' not in r],open('/tmp/planner/training.json','w'))
