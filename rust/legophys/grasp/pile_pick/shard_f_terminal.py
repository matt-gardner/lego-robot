"""Supplement raw GRASP pass with original task semantics: actually held off its initial support at the terminal state."""
import json
from pathlib import Path
import numpy as np
from shard_c_collect import save

def audit(row):
 f=row/'terminal_grasp.json'
 if f.exists():return json.loads(f.read_text())
 with np.load(row/'episode.npz') as d:
  r=json.loads(str(d['result']));T=int(d['target']);t=d['t'];b=d['bodies'][:,T];k=np.searchsorted(t,.5-1e-8);dz=float(1000*(b[-1,2]-b[k,2]));touch=json.loads(str(d['touch']));tail=np.flatnonzero(t>=t[-1]-.5);links=[[int(a) for a,body in touch[i] if body==T+1 and a in (4,5)] for i in tail];contact=bool(links[-1]);raw=bool(r.get('grasp_pass'));floor=float(r.get('final_z_above_rest_mm',0));out=dict(raw_grasp_pass=raw,terminal_body_origin_lift_from_settled_mm=dz,terminal_surface_gap_to_floor_mm=floor,final_observation_interval_jaw_links=links[-1],last_half_second_contact_observations=sum(bool(x) for x in links),last_half_second_observations=len(tail),original_hold=r.get('grasp_hold'),physical_terminal_hold=bool(raw and dz>0 and floor>0 and contact),note='Measured target-jaw contact required at endpoint of the original hold; no pile clearance threshold. Floor gap is geometry, not a simulator input.')
 save(f,out);return out
