"""Supplement raw GRASP pass with original task semantics: actually held off its initial support at the terminal state."""
import json
from pathlib import Path
import numpy as np
from shard_c_collect import save

def audit(row):
 f=row/'terminal_grasp_v2.json'
 if f.exists():return json.loads(f.read_text())
 with np.load(row/'episode.npz') as d:
  r=json.loads(str(d['result']));T=int(d['target']);t=d['t'];b=d['bodies'][:,T];k=np.searchsorted(t,.5-1e-8);dz=float(1000*(b[-1,2]-b[k,2]));touch=json.loads(str(d['touch']));tail=np.flatnonzero(t>=t[-1]-.5);links=[[int(a) for a,body in touch[i] if body==T+1 and a in (4,5)] for i in tail];contact=bool(links[-1]);raw=bool(r.get('grasp_pass'));floor=float(r.get('final_z_above_rest_mm',0));out=dict(raw_grasp_pass=raw,terminal_body_origin_lift_from_settled_mm=dz,terminal_surface_gap_to_floor_mm=floor,final_observation_interval_jaw_links=links[-1],last_half_second_contact_observations=sum(bool(x) for x in links),last_half_second_observations=len(tail),original_hold=r.get('grasp_hold'),physical_terminal_hold=bool(raw and dz>0 and floor>0 and contact),note='Measured target-jaw contact required at endpoint of the original hold; no pile clearance threshold. Floor gap is geometry, not a simulator input.')
  import pile_pick as p
  shapes=[p.shape_points(s) for s in json.loads(str(d['texts']))];poses=d['bodies'];phase=d['phase'];j=len(phase)-1
  while j>=0 and phase[j] in ('hold','rest'):j-=1
  hold=list(range(j+1,len(t)));assert hold
  gaps=[];gain=[];jaws=[]
  for i in hold:
   w=p.world_points(poses[i],shapes);g=w[T];lo=g[:,:2].min(0)-.00001;hi=g[:,:2].max(0)+.00001;top=max([p.TABLE_Z]+[x[:,2].max() for k0,x in enumerate(w) if k0!=T and np.all(x[:,:2].max(0)>=lo) and np.all(x[:,:2].min(0)<=hi)])
   gaps.append(float((g[:,2].min()-top)*1000));gain.append(float((b[i,2]-b[k,2])*1000));jaws.append(sorted({int(a) for a,body in touch[i] if body==T+1 and a in (4,5)}))
  off=min(gaps)>.01 and min(gain)>0
  out.update(physical_terminal_hold=bool(raw and off and all(jaws)),full_hold_observations=len(hold),full_hold_jaw_intervals=sum(bool(x) for x in jaws),full_hold_both_jaws_intervals=sum(len(x)==2 for x in jaws),full_hold_minimum_support_gap_mm=min(gaps),full_hold_minimum_lift_mm=min(gain),geometrically_proven_off_support=bool(off),note='Conservative actual transformed geometry at all measured hold/rest frames (table and every XY-overlapping neighbor bounds plus 10um skin). Nonpositive bound is inconclusive, never acceptance. Original thresholds and original outcome unchanged.')
 save(f,out);return out
