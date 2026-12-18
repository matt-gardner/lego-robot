"""Append-only private terminal support evidence; do not treat a peak lift and shared rest as a held object."""
from collect import *
def audit(d,m):
 f=d/'terminal_hold_geometry_v2.json'
 if f.is_file():return json.loads(f.read_text())
 with np.load(d/'episode.npz') as z:
  t=z['t'];b=z['bodies'];T=m['target'];links=json.loads(str(z['touch']));idx=np.flatnonzero(t>=t[-1]-.5);named=[{l for l,i in links[j] if i==T+1 and l in (4,5)} for j in idx];shapes=[shape_points(s) for s in json.loads(str(z['texts']))];P=b[-1];wp=world_points(P,shapes);tw=wp[T];lo=tw[:,:2].min(0);hi=tw[:,:2].max(0);bot=tw[:,2].min();near=[w for i,w in enumerate(wp) if i!=T and (w[:,:2].max(0)>=lo-.00001).all() and (w[:,:2].min(0)<=hi+.00001).all()];table=-.003;sup=max([table]+[w[:,2].max() for w in near]);height=float((bot-sup)*1000);terminal_gain=float((P[T,2]-b[np.argmin(abs(t-.5)),T,2])*1000);off=height>.01
  phase=z['phase'];j=len(phase)-1
  while j>=0 and phase[j] in ('hold','rest'):j-=1
  assert j+1<len(phase),'no terminal hold/rest observations';idx=np.arange(j+1,len(t));named=[{l for l,i in links[h] if i==T+1 and l in (4,5)} for h in idx];clear=[];gain=[]
  for h in idx:
   clouds=world_points(b[h],shapes);w0=clouds[T];lo=w0[:,:2].min(0)-.00001;hi=w0[:,:2].max(0)+.00001;zmax=max([table]+[w[:,2].max() for k,w in enumerate(clouds) if k!=T and (w[:,:2].max(0)>=lo).all() and (w[:,:2].min(0)<=hi).all()]);clear.append(float((w0[:,2].min()-zmax)*1000));gain.append(float((b[h,T,2]-b[np.argmin(abs(t-.5)),T,2])*1000))
  off=min(clear)>.01 and min(gain)>0
  result=dict(through_last_measured_hold_from_s=float(t[idx[0]]),through_last_measured_hold_to_s=float(t[-1]),minimum_clearance_all_hold_observations_mm=min(clear),minimum_height_gain_all_hold_observations_mm=min(gain),terminal_named_jaw_contact_intervals=sum(bool(x) for x in named),terminal_both_named_jaw_intervals=sum(x=={4,5} for x in named),intervals=len(idx),final_interval_named_jaw_links=sorted(named[-1]),terminal_body_z_gain_from_settled_mm=terminal_gain,terminal_geometry_bottom_above_table_mm=float((bot-table)*1000),conservative_vertical_clearance_mm=height,conclusive_off_support=bool(off),passes=bool(off and terminal_gain>0 and all(bool(x) for x in named)),method='Original 30 Hz accumulated named jaw contacts; original final transformed geometry bounding boxes over every intersecting XY AABB plus table. Positive lower bound proves separation, nonpositive is inconclusive, never acceptance. Original trajectory/results unchanged.');save(f,result);return result
if __name__=='__main__':
 d=Path(sys.argv[1]);m=json.loads((d/'manifest.json').read_text());print(json.dumps(audit(d,m)))
