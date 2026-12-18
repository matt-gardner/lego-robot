"""Tap the canonical verifier's pre-control hook; never synthesize velocities."""
from pathlib import Path
import sys,os,runpy,json
import numpy as np
src=Path(sys.argv[1]); tools=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(tools))
with np.load(src) as d:r=json.loads(str(d['result']));t=d['t'];q_obs=d['q'];cmd=d['cmd']
for k,v in r['env'].items():
 if v is None:os.environ.pop(k,None)
 else:os.environ[k]=v
os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file'])
import pile_pick as p
original=p.control;q=[];dq=[];actual=[] # at obs tick k, prior applied = actual[k-1], never actual[k]
def tap(w,c):
 q.append(w.joints());dq.append(w.joint_velocities());target=p.ff(w,c);actual.append(target);w.control(target)
p.control=tap
# Observe canonical per-tick ledger totals, not a second solver or altered projection path.
sys.path.insert(0,str(tools.parents[1]/'fasttests'))
from work_energy_window import WorkEnergy
from energy_bins import Bins
bins=Bins();post_orig=WorkEnergy.post
with np.load(src) as z:ph=z['tick_phase'];named=int(z['target'])+1
support=[];hold=[];is_grasp=bool(r.get('grasp_pass'));hs=len(ph)
if is_grasp:
 while hs>0 and ph[hs-1] in ('hold','rest'):hs-=1
def post_observe(acc,w):
 post_orig(acc,w);phase=str(ph[acc.ticks-1]);bins.tap(acc,phase)
 if is_grasp and acc.ticks>hs:
  acontacts=sorted({int(l) for l,b,*_ in w.current_arm_contacts() if int(b)==named});nonarm_contacts=sum(1 for a,b,*_ in w.current_contacts() if named in (int(a),int(b)));jaw_z=0.;other_mag=0.
  for pair in (w.impulse_ledger()['last_native_interval'] or {}).get('pairs',[]):
   for side,sign in [('a',-1),('b',1)]:
    own=pair[side];other=pair['b' if side=='a' else 'a']
    if own.get('kind')!='pile' or own.get('body_id')!=named:continue
    vec=np.asarray(pair['impulse_on_b_world_ns'])*sign
    if other.get('kind')=='arm' and other.get('link',other.get('link_id',other.get('body_id'))) in (4,5):jaw_z+=float(vec[2])
    else:other_mag+=float(np.linalg.norm(vec))
  hold.append((acc.ticks,acontacts,nonarm_contacts,jaw_z,other_mag))
 if r.get('command')=='place' and phase in ('release','retract','rest'):
  vals={};partners={};led=w.impulse_ledger()['last_native_interval'] or {}
  for row in led.get('pairs',[]):
   for side,sign in [('a',-1),('b',1)]:
    own=row[side];other=row['b' if side=='a' else 'a']
    if own.get('kind')=='pile' and own.get('body_id')==named:
     kind=other['kind'];key=json.dumps(other,sort_keys=True);iz=float(sign*row['impulse_on_b_world_ns'][2]);vals[kind]=vals.get(kind,0.)+iz;partners[key]=partners.get(key,0.)+iz
  support.append(dict(tick=acc.ticks,phase=phase,vertical_impulses_Ns=vals,partners=partners))
WorkEnergy.post=post_observe
verified=runpy.run_path(str(tools/'s1750_verify.py'),run_name='__main__');p.control=original
WorkEnergy.post=post_orig;bins.tap(verified['acc'],ph[-1],True)
j=json.loads(src.with_suffix('.verify.json').read_text());assert len(bins.rows)==(len(ph)+49)//50 and abs(sum(b['system_excess_uJ'] for b in bins.rows)-j['energy_whole']['system_excess_uJ'])<1e-5
src.with_name('component_windows.json').write_text(json.dumps(dict(width_ticks=50,dt=r['dt'],semantics='deltas of unchanged canonical untagged ledger; diagnostic signs are not new acceptance thresholds',windows=bins.rows),separators=(',',':'))+'\n');q=np.asarray(q);dq=np.asarray(dq);ticks=np.rint(t/r['dt']).astype(int);assert q.shape==dq.shape==cmd.shape and np.isfinite(dq).all()
if j['bit_exact_all'] and is_grasp and hold:
 assert [v[0] for v in hold]==list(range(hs+1,len(ph)+1));mg=float(verified['acc'].M[named-1])*9.81;dt=float(r['dt']);frac=float(sum(v[3] for v in hold)/(len(hold)*mg*dt));other=float(max(v[4] for v in hold)/dt);uniform=all(bool(v[1]) and set(v[1])<={4,5} and v[2]==0 and v[4]==0 for v in hold);proof=dict(exact_replay=True,source_sha256=j['sha256'],target_index=named-1,first_tick=hs+1,last_tick=len(ph),duration_s=len(hold)*dt,weight_N=mg,jaw_vertical_support_fraction_of_weight=frac,peak_nonjaw_contact_force_magnitude_N=other,all_ticks_only_named_jaw_contacts_no_other_surface=uniform,terminal_jaw_links=hold[-1][1],passes=bool(uniform and len(hold)*dt>=.5 and .98<=frac<=1.02),rows=hold,columns=['completed_tick','native_arm_contact_links','native_non_arm_contact_count','signed_named_jaw_vertical_impulse_Ns','non_jaw_summed_impulse_norm_Ns']);src.with_name('native_hold_support.json').write_text(json.dumps(proof,separators=(',',':'))+'\n')
if j['bit_exact_all'] and support:
 last_nonrest=max(i for i,phase in enumerate(ph,1) if phase!='rest');rest=[s for s in support if s['phase']=='rest' and s['tick']>last_nonrest];n=len(rest);mg=float(verified['acc'].M[named-1])*9.81;step=float(r['dt']);assert n>0 and mg>0
 v=np.array([s['vertical_impulses_Ns'].get('static',0.) for s in rest]);other=np.array([s['vertical_impulses_Ns'].get('arm',0.)+s['vertical_impulses_Ns'].get('pile',0.) for s in rest]);receipt=dict(diagnostic_only=True,does_not_change_original_gates=True,bit_exact_reference_sha256=j['sha256'],target_index=named-1,rest_ticks=n,rest_duration_s=n*step,target_weight_N=mg,ticks_with_positive_static_upward_impulse=int((v>0).sum()),rest_mean_static_upward_force_N=float(v.mean()/step),rest_static_fraction_of_weight=float(v.mean()/step/mg),rest_peak_abs_nonstatic_vertical_force_N=float(np.abs(other).max()/step),terminal_static_upward_impulse_Ns=float(v[-1]),rows=support);src.with_name('target_release_support_ledger.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
if j['bit_exact_all']:
 final_world=verified['w'];endpoint={'tick':len(cmd),'exact_replay':True,'target_index':named-1,'jaw_links':sorted({int(l) for l,b,*_ in final_world.current_arm_contacts() if int(b)==named and int(l) in (4,5)}),'other_body_contacts':[(int(a),int(b),float(gap)) for a,b,gap in final_world.current_contacts() if named in (int(a),int(b))]};src.with_name('native_endpoint.json').write_text(json.dumps(endpoint)+'\n');final_q=np.asarray(final_world.joints());final_dq=np.asarray(final_world.joint_velocities());observed=ticks<len(q);assert np.array_equal(q[ticks[observed]],q_obs[observed]);assert ticks[-1]!=len(q) or np.array_equal(final_q,q_obs[-1]);np.savez_compressed(src.parent/'terminal_measured_state.npz',q_rad=final_q,qdot_rad_s=final_dq,completed_tick=len(cmd),time_s=len(cmd)*r['dt']);np.savez_compressed(src.parent/'pre_action_joints.npz',q_rad=q,qdot_rad_s=dq,servo_setpoint_after_ff_rad=np.array(actual),pre_time_s=np.arange(len(q))*r['dt'],obs_completed_ticks=ticks)
