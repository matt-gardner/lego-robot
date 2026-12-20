"""Read-only reconstruction of an archived conservative sweep scalar, preserving vertex owners. No world build, IK or physics steps."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'))
from pile_pick import TABLE_Z,shape_points,world_points

def inspect(d):
    read=lambda p:json.loads(p.read_bytes()); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    m=read(d/'manifest.json');plan=read(d/'landing_plan.json');f=d/'acquisition/episode.npz';pf=Path(m['pile'])/'pile.json'
    assert sha(f)==plan['prefix_sha256']==m['prefix_sha256'] and sha(pf)==m['pile_sha256'];parts=read(pf)['plan'];T=m['target']
    with np.load(f,allow_pickle=False) as z:poses=z['bodies'][-1];loc=[shape_points(x) for x in json.loads(str(z['texts']))]
    pts=world_points(poses,loc);origin=poses[T,:3];assert np.array_equal(origin,plan['held_origin_m']);rad=np.linalg.norm(loc[T],axis=1).max();zmin=pts[T][:,2].min();assert zmin==plan['held_bottom_z_m']
    v=np.vstack([g for i,g in enumerate(pts) if i!=T]);ids=np.concatenate([np.full(len(g),i) for i,g in enumerate(pts) if i!=T]);mask=(v[:,2]>TABLE_Z+.001)&(v[:,2]>=zmin-.002);v=v[mask];ids=ids[mask];tree=cKDTree(v[:,:2]);out=[]
    for r in plan['candidates']:
        if 'sweep_clearance_conservative_m' not in r:continue
        xy=np.linspace(origin[:2],r['xy_m'],15);dist,idx=tree.query(xy);clear=dist-rad;val=r['sweep_clearance_conservative_m'];assert abs(clear.min()-val)<1e-12
        kk=np.flatnonzero(abs(clear-val)<1e-12);owners=set()
        for k in kk:owners.update(map(int,ids[tree.query_ball_point(xy[k],dist[k]+1e-12)]))
        out.append(dict(direction_deg=r['dir_deg'],shift_mm=1000*r['shift_m'],samples=kk.tolist(),owners=sorted(owners),part_ids=[parts[i]['part_id'] for i in sorted(owners)],min_mm=1000*clear.min(),next_min_mm=1000*clear[1:].min(),nearest_sample_point_m=v[idx[kk[0]]].tolist()))
    return dict(radius_mm=1000*rad,height_cut_mm=1000*(zmin-.002),rows=out)
if __name__=='__main__':print(json.dumps(inspect(Path(sys.argv[1])),indent=2))
