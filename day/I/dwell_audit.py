"""Read-only camera-aligned dwell diagnostic. Never changes timing or implies crops can be replayed."""
from collect import root,continuous,sha,now,save
import json,sys
import numpy as np

MINS=.15
# Deliberately narrow candidate phases: settling, holds, contact, seating, release and terminal observations remain protected.
CANDIDATE_PHASES={'approach','retract'}

def inspect(d):
 m=json.loads((d/'manifest.json').read_text());source=d/'episode.npz';assert m['recording_sha256']==sha(source);dt=m['result']['dt'];ranges=[];duration={};quiet={}
 with np.load(source,allow_pickle=False) as z,np.load(d/'pre_action_joints.npz',allow_pickle=False) as native:
  t=z['t'];ticks=native['obs_completed_ticks'];q=native['q_rad'];v=native['qdot_rad_s'];cmd=z['cmd'];ph=z['tick_phase'];b=z['bodies'];L=z['links'];contact=json.loads(str(z['touch']));assert np.allclose(ticks*dt,t,rtol=0,atol=1e-10) and np.all(np.diff(ticks)>0);assert len(q)==len(ph)==len(cmd) and len(contact)==len(t)
  for name in np.unique(ph):duration[str(name)]=round(float(np.sum(ph==name)*dt),6)
  for i,(l,r) in enumerate(zip(ticks[:-1],ticks[1:])):
   assert 0<=l<r<=len(cmd);name=str(ph[l]);
   if np.any(ph[l:r]!=name) or contact[i+1]:continue
   if not np.all(cmd[l:r]==cmd[l]) or np.max(abs(v[l:r]))>.02:continue
   # Bound translation and orientation of every native link and pile body, not just the named target.
   still=True
   for a in (b,L):
    start,end=a[i],a[i+1];dp=np.linalg.norm(end[:,:3]-start[:,:3],axis=1);qs=start[:,3:7];qe=end[:,3:7];cos=np.abs(np.sum(qs*qe,axis=1))/(np.linalg.norm(qs,axis=1)*np.linalg.norm(qe,axis=1));ang=np.rad2deg(2*np.arccos(np.clip(cos,0,1)));still &= dp.max()<=.00005 and ang.max()<=.05
   if not still:continue
   if ranges and ranges[-1]['phase']==name and ranges[-1]['end_tick_exclusive']==int(l) and np.array_equal(cmd[l],cmd[ranges[-1]['start_tick']]):ranges[-1]['end_tick_exclusive']=int(r)
   else:ranges.append(dict(phase=name,start_tick=int(l),end_tick_exclusive=int(r)))
  ranges=[x for x in ranges if (x['end_tick_exclusive']-x['start_tick'])*dt>=MINS];
  for x in ranges:
   x['seconds']=round((x['end_tick_exclusive']-x['start_tick'])*dt,6);x['review_candidate_only']=x['phase'] in CANDIDATE_PHASES;quiet[x['phase']]=round(quiet.get(x['phase'],0)+x['seconds'],6)
 return dict(id=m['attempt_id'],command=m['command'],sha256=m['recording_sha256'],seconds_by_phase=duration,quiet_seconds_by_phase=quiet,candidate_seconds=sum(x['seconds'] for x in ranges if x['review_candidate_only']),ranges=ranges)

def main():
 assert continuous;size=int(sys.argv[1]) if len(sys.argv)>1 else 14;assert size>0;index=root/f'checkpoints/review-first-{size}-grounded.json';dest=root/f'checkpoints/dwell-first-{size}.json';assert not dest.exists();assert len(json.loads(index.read_text())['rows'])==size;rows=[inspect(root/r['id']) for r in json.loads(index.read_text())['rows']];save(dest,dict(created=now(),source_index_sha256=sha(index),thresholds=dict(min_duration_s=MINS,all_native_joint_speed_max_rad_s=.02,per_observation_max_body_or_link_displacement_mm=.05,per_observation_max_body_or_link_rotation_deg=.05),candidate_phases=sorted(CANDIDATE_PHASES),interpretation='Consecutive camera intervals with constant nominal commands, slow measured native joints, no recorded arm contact entries and low measured motion across all bodies/links. The criterion is descriptive, not proof of no contact or no dynamics. Only approach/retract spans are flagged for inspection. No timing changed and no crop authorized.',rows=rows));print('reviewed',len(rows),'nominal simulation seconds',sum(sum(x['seconds_by_phase'].values()) for x in rows),'candidate seconds',sum(x['candidate_seconds'] for x in rows),'total quiet seconds including protected',sum(sum(x['quiet_seconds_by_phase'].values()) for x in rows));print(dest,sha(dest))
if __name__=='__main__':main()
