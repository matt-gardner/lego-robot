"""Rank reachable fallback headings by nearby non-target material in the jaws.
A sparse local comparison at grasp is NOT a full approach clearance check.
"""
import numpy as np
from pick_plan import ArmVolumes

def nearby_cloud(wp,target):
    p=wp[target];lo=p.min(0)-.05;hi=p.max(0)+.05;cloud=[];ids=[]
    for i,points in enumerate(wp):
        if i==target:continue
        pts=points[np.all((points>=lo)&(points<=hi),axis=1)]
        if len(pts):cloud.append(pts);ids.extend([i]*len(pts))
    return (np.vstack(cloud) if cloud else np.empty((0,3))),np.asarray(ids,dtype=int)

def finger_volumes(doc):
    v=ArmVolumes(doc);v.geoms=[g for g in v.geoms if g[0] in (4,5)];assert {g[0] for g in v.geoms}=={4,5};return v

def measure(w,v,cloud,ids,at,opened,closed):
    totals=[];pieces=set()
    for jaw in np.linspace(opened,closed,5):
        hit,_=v.hits(w.arm_fk(np.r_[at,jaw].tolist()),cloud);totals.append(int(hit.sum()));pieces.update(ids[hit].tolist())
    return dict(other_piece_indices=sorted(pieces),sample_hits=totals,score=[len(pieces),sum(totals)])
