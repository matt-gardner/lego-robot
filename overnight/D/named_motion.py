"""Per-attempt canonical command/target attribution, including aborted GRASP without a hold phase. Never feeds policy inputs."""
from collect import *
from pile_pick import quat_rot

def audit(row):
 m=json.loads((row/'manifest.json').read_text());src=row/'episode.npz';d=np.load(src,allow_pickle=False);r=json.loads(str(d['result']));T=m['target'];cmd=m['command'];assert int(d['target'])==T and r['part']==m['part'] and m['recording_sha256']==sha(src);ts=d['t'];B=d['bodies'];ph=d['phase'];touch=json.loads(str(d['touch']));assert len(ts)==len(B)==len(touch);i0=int(np.argmin(abs(ts-.5)));assert abs(ts[i0]-.5)<1e-8
 p0=B[i0,T,:3];q0=B[i0,T,3:];P=B[:,:,0:3];shift=np.linalg.norm(P-P[i0],axis=2)*1000;mask=np.arange(P.shape[1])!=T;neigh=np.where(mask)[0];summary={}
 for k in dict.fromkeys(ph.tolist()):
  ii=np.flatnonzero(ph==k);i,j=int(ii[0]),int(ii[-1]);contacts=set();named_ticks=[]
  for l in ii:
   for link,bid in touch[l]:
    if int(bid)>0:contacts.add((int(link),int(bid)-1));
    if int(bid)==T+1:named_ticks.append(int(l))
  nd=shift[j,mask];nmax=int(neigh[nd.argmax()]);summary[k]=dict(first_obs_s=float(ts[i]),last_obs_s=float(ts[j]),target_start_shift_mm=float(shift[i,T]),target_end_shift_mm=float(shift[j,T]),target_world_dz_mm=float((P[j,T,2]-p0[2])*1000),target_contact_observation_bins=len(set(named_ticks)),target_link_ids=sorted({link for link,b in contacts if b==T}),non_target_contact_body_indices=sorted({b for _,b in contacts if b!=T}),largest_other_end_shift_mm=float(nd.max()),largest_other_end_shift_body=nmax)
 out=dict(command=cmd,declaration_source='generation manifest command and immutable episode target; GRASP_ONLY route stays GRASP even when empty and aborted before hold',target=T,part=m['part'],recording_sha256=m['recording_sha256'],original_picked=r.get('picked'),original_pass=r.get('pass') if cmd in ('view','push') else bool(r.get('grasp_pass')) if cmd=='grasp' else bool(r.get('picked') and r.get('placed')),original_aborted=r.get('aborted',False),hold_observed=bool(np.any(ph=='hold')),sampled_final_s=float(ts[-1]),control_end_s=float(len(d['cmd'])*r['dt']),phase=summary)
 if cmd in ('push','place'):
  decl=np.fromstring(r['env']['GOAL'],sep=',');executed=d['goal'][:2];end=P[-1,T].copy();start=p0.copy()
  if cmd=='push':
   v=shape_points(json.loads(str(d['texts']))[T])@quat_rot(q0).T+p0;start=(v.min(0)+v.max(0))/2;local=quat_rot(q0).T@(start-p0);end=end+quat_rot(B[-1,T,3:])@local
  out['declared_goal_audit']=dict(point='fixed-in-part initial world AABB center' if cmd=='push' else 'target body origin',xy_declared_m=decl.tolist(),xy_stored_m=executed.tolist(),unchanged=bool(np.array_equal(decl,executed)),observed_xy_moved_mm=float(np.linalg.norm(end[:2]-start[:2])*1000),last_observation_error_mm=float(np.linalg.norm(end[:2]-decl)*1000),original_final_error_mm=r.get('final_xy_error_mm'))
 save(row/'named_motion.json',out)
if __name__=='__main__':
 for m in sorted(root.glob('D*/manifest.json')):
  if json.loads(m.read_text())['status']=='recorded' and not (m.parent/'named_motion.json').exists():audit(m.parent)
