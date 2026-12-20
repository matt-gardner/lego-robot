"""Settled-scene sampled pickup sweep. Adapted from H e0e478a's Sweep.
Geometry is a pre-motion screen, not proof of actual jaw contact or a hold.
"""
import numpy as np
from scipy.spatial import cKDTree
import pick_plan as plan
from pile_pick import world_points

def vertical_width_check(points,heading):
    """Same whole-body bound as plan_targets; local/tilted pinches use their own section."""
    ctr=(points.min(0)+points.max(0))/2;axis=np.array([np.cos(heading),np.sin(heading)])
    width=2*float(np.abs((points[:,:2]-ctr[:2])@axis).max())
    return dict(width_mm=1000*width,limit_mm=1000*plan.MAX_GRASP_WIDTH,within_width=width<=plan.MAX_GRASP_WIDTH)

class RouteSweep:
    def __init__(self,doc,poses,texts,target,geometry_cache=None):
        self.vol=plan.ArmVolumes(doc)
        cloud=world_points(poses,plan._local_points(texts,plan.dense_points,geometry_cache))
        self.points=np.vstack([g for i,g in enumerate(cloud) if i!=target]);self.parts=np.concatenate([np.full(len(g),i) for i,g in enumerate(cloud) if i!=target]);self.tree=cKDTree(self.points)
    def check(self,w,home,above,at,opened,closed):
        a=np.r_[home[:5],opened];b=np.r_[above[:5],opened];c=np.r_[at[:5],opened];d=np.r_[at[:5],closed]
        for phase,path in [('approach',plan._segment(a,b,16)),('descend',plan._segment(b,c,16)),('close',plan._segment(c,d,8))]:
            for k,q in enumerate(path):
                links=w.arm_fk(q.tolist());centres=[np.asarray(links[li][:3])+plan.quat_rot(links[li][3:])@pos for li,_,pos,_,_,_ in self.vol.geoms]
                ids=np.unique([i for sub in self.tree.query_ball_point(centres,[g[-1] for g in self.vol.geoms],p=np.inf) for i in sub]).astype(int)
                if len(ids):
                    hit,who=self.vol.hits(links,self.points[ids]);
                    if hit.any():return dict(clear=False,phase=phase,sample=k,link_indices=np.unique(who[hit]).tolist(),other_piece_indices=np.unique(self.parts[ids[hit]]).tolist())
        return dict(clear=True)

def count_contacts(store,phase,contacts,target):
    row=store.setdefault(phase,dict(ticks=0,neighbor_jaw_ticks=0,neighbor_ticks_by_native_id={},bilateral_target_ticks=0,current_bilateral_run=0,longest_bilateral_run=0))
    jaws={l for l,b,*_ in contacts if b==target+1 and l in (4,5)};others={int(b) for l,b,*_ in contacts if b>0 and b!=target+1 and l in (4,5)}
    row['ticks']+=1;row['neighbor_jaw_ticks']+=bool(others)
    for b in others:row['neighbor_ticks_by_native_id'][b]=1+row['neighbor_ticks_by_native_id'].get(b,0)
    both=jaws=={4,5};row['bilateral_target_ticks']+=both;row['current_bilateral_run']=(row['current_bilateral_run']+1) if both else 0;row['longest_bilateral_run']=max(row['longest_bilateral_run'],row['current_bilateral_run'])
