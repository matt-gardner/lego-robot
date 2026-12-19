"""Use actual robot FK and the established mesh sweep before selecting a pickup heading."""
import numpy as np
import pick_plan as plan
from pile_pick import world_points

class Sweep:
    def __init__(self,doc,poses,texts,target):
        self.vol=plan.ArmVolumes(doc)
        cloud=world_points(poses,[plan.dense_points(t) for t in texts]); self.pts=np.vstack([g for i,g in enumerate(cloud) if i!=target]);self.parts=np.concatenate([np.full(len(g),i) for i,g in enumerate(cloud) if i!=target]);
        # Same local workspace as the established pick planner, includes all non-target links/parts in range.
        ctr=(cloud[target].min(0)+cloud[target].max(0))/2;near=np.linalg.norm(self.pts[:,:2]-ctr[:2],axis=1)<.15;self.pts=self.pts[near];self.parts=self.parts[near]
        from scipy.spatial import cKDTree
        self.tree=cKDTree(self.pts)
    def check(self,w,home,above,at,opened,closed):
        a=np.r_[home[:5],opened];b=np.r_[above[:5],opened];c=np.r_[at[:5],opened];d=np.r_[at[:5],closed]
        for phase,path in [('approach',plan._segment(a,b,16)),('descend',plan._segment(b,c,16)),('close',plan._segment(c,d,8))]:
            for q in path:
                links=w.arm_fk(q.tolist());centres=[np.asarray(links[li][:3])+plan.quat_rot(links[li][3:])@pos for li,_,pos,_,_,_ in self.vol.geoms];idx=self.tree.query_ball_point(centres,[g[-1] for g in self.vol.geoms],p=np.inf)
                idx=np.unique([i for sub in idx for i in sub]).astype(int)
                if len(idx):
                    hit,who=self.vol.hits(links,self.pts[idx]);
                    if hit.any():return dict(clear=False,phase=phase,link=int(np.bincount(who[hit]).argmax()),parts=np.unique(self.parts[idx[hit]]).tolist())
        return dict(clear=True)


def select_base(poses,texts,target,centre,radial_yaw,r,robot_path,open_frac):
    """Search rigid base placements before freezing or stepping, leaving the pile intact."""
    import json,math
    from pathlib import Path
    from legophys import robot_file
    import dense_tilt,jaw_geom
    doc=json.loads(Path(robot_path).read_text()); w,robot=robot_file.load(str(robot_path)); home=np.array(w.joints()); low,high=w.arm_limits()[5]; opened=low+open_frac*(high-low);plan.JAW_TABLE=jaw_geom.jaw_table(doc,w,robot,home); trials=[]
    for side in (0,90,-90,180):
        yaw=radial_yaw+math.radians(side); c,s=math.cos(yaw),math.sin(yaw); off=np.array([r,0])-np.array([[c,-s],[s,c]])@centre; P=dense_tilt._place_P(poses,yaw,off); sweep=Sweep(doc,P,texts,target); pts=plan.dense_points(texts[target])@plan.quat_rot(P[target,3:]).T+P[target,:3]
        for k,h in enumerate(plan.headings(P[target])):
            g=plan.grasp_pose(w,robot,pts,h,home);check=sweep.check(w,home,g[1],g[0],opened,plan.CLOSE) if g else dict(clear=False,phase='ik');trials.append(dict(side_deg=side,heading_idx=k,**check))
            if check['clear']:return dict(yaw_deg=math.degrees(yaw),off=off.tolist(),trials=trials,found=True)
    return dict(found=False,trials=trials)
