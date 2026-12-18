"""One read-only counterfactual: isolate whether VIEW passive component flags follow the accepted cold scene without the arm motion. NEVER an episode or a clearance of an energy flag."""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np
row=Path(sys.argv[1]);m=json.loads((row/'manifest.json').read_text());assert m['seed']==1871 and m['command']=='view';original=json.loads((row/'episode.verify.json').read_text());assert original['bit_exact_all'];out=row/'idle_counterfactual.json';assert not out.exists();os.environ.update(m['env']);r=m['result'];os.environ.update({k:v for k,v in r['env'].items() if v is not None});os.environ.update(PILE=m['pile'],ROBOT_FILE=r['robot_file']);repo=Path(__file__).resolve().parents[2];tools=repo/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(tools));sys.path.insert(0,str(repo/'rust/legophys/fasttests'));import legophys,pile_pick as p
from work_energy_window import WorkEnergy
sha=lambda x:hashlib.file_digest(open(x,'rb'),'sha256').hexdigest();assert sha(legophys._native.__file__)==m['native_sha256'] and sha(p.ROBOT)==m['robot_sha256'] and sha(row/'episode.npz')==m['recording_sha256'] and legophys.CONFIG==r['legophys_config'];w,*_=p.build();assert w.dt==.002
with np.load(row/'episode.npz') as z:ticks=np.rint(z['t']/w.dt).astype(int);b=z['bodies'];c=z['cmd'];q=z['q']
acc=WorkEnergy(w);j=0;worst=np.zeros(2);max_q_delta=0.;arm_contacts=0
for i in range(len(c)+1):
 if j<len(ticks) and i==ticks[j]:
  delta=np.asarray(w.poses())-b[j];worst=np.maximum(worst,[np.linalg.norm(delta[:,:3],axis=1).max()*1000,np.abs(delta[:,3:]).max()]);max_q_delta=max(max_q_delta,float(np.abs(np.asarray(w.joints())-q[j]).max()));j+=1
 if i==len(c):break
 p.control(w,c[0]);acc.pre(w);w.step(1);acc.post(w);arm_contacts+=len(w.current_arm_contacts())
 if (i+1)%500==0:print('idle',i+1,'/',len(c),flush=True)
assert j==len(ticks);rr=acc.report();oo=original['energy_whole'];metrics=('system_excess_uJ','worst_static_work_uJ','worst_static_part','static_ok','part_part_ok','W_proj_total_uJ');cmp={k:{'idle':rr[k],'recorded':oo[k],'equal':rr[k]==oo[k]} for k in metrics};out.write_text(json.dumps(dict(diagnostic_only=True,not_training_data=True,original_flags_unchanged=True,source_sha256=m['recording_sha256'],constant_nominal_target_rad=c[0].tolist(),control_count=len(c),frames=j,idle_arm_contact_entries=arm_contacts,original_arm_contact_entries=r.get('arm_part_contact_ticks'),max_arm_joint_difference_rad=max_q_delta,max_body_xyz_difference_mm=worst[0],max_body_quaternion_component_difference=worst[1],body_poses_bit_exact_at_all_original_frames=bool((worst==0).all()),component_comparison=cmp,exact_same_static_over_tol=oo['static_over_tol']==[list(x) for x in rr['static_over_tol']],idle_energy=rr,interpretation='Same reset, same canonical ledger and time, first nominal command held fixed for all ticks. Equality localizes any shared accounting symptom to background dynamics; it does not explain the underlying solver mechanism, waive component gates, prove an accepted demonstration or replace the original replay.'),indent=2,default=lambda v:v.item())+'\n')
