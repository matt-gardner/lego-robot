"""One bounded specialist lane: raised-edge grasp on compact accepted piles. Never label bbox overlap as support."""
import os,json,sys,time,subprocess,datetime,traceback
from pathlib import Path
import numpy as np
import pile_pick as p
from shard_c_collect import OUT,ID,ROB,HERE,load,save,sha,jobs,calls,cutoff

def tryedge(job):
 _,_,seed,pile,entry,h,_,_=job
 name=f'C-edge-{seed}-grasp';row=OUT/name
 if row.exists():return
 pj,P,texts=load(pile);loc=[p.shape_points(x) for x in texts];wp=p.world_points(P,loc);a=np.array([v.min(0) for v in wp]);b=np.array([v.max(0) for v in wp]);ctr=(a+b)/2;rad=np.linalg.norm(ctr[:,:2]-ctr[:,:2].mean(0),axis=1);rad=rad.argsort().argsort()/(len(rad)-1)
 cand=[]
 for i in range(len(P)):
  # Local thickness is the narrowest dimension, aligned with (roughly) vertical; raised edge gives insertion clearance.
  ext=np.ptp(loc[i],axis=0);thin=int(ext.argmin());z=abs(float(p.quat_rot(P[i,3:])[2,thin]));occ=np.all(np.minimum(b[:,:2],b[i,:2]+.002)>np.maximum(a[:,:2],a[i,:2]-.002),axis=1);occ[i]=False;over=int((occ & (b[:,2]>b[i,2]-.002)).sum());near=int((np.linalg.norm(ctr[:,:2]-ctr[i,:2],axis=1)<.035).sum()-1)
  if ext[thin]>.012 or ext.max()<.028 or z<.55 or z>.9999 or b[i,2]-p.TABLE_Z<.015:continue
  score=abs(z-.93)*14+max(0,over-1)*1.5+max(0,.35-rad[i])*5+10*max(0,.04-ext.max())-.35*(over==1);cand.append((score,i,over,near,z,ext[thin]))
 if not cand:return
 _,i,over,near,z,thick=min(cand);target=pj['plan'][i]['part_id']; row.mkdir();env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LP_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LEGOPHYS_PROFILE='exact',LEGOPHYS_STICK_R1='1',ARM_DT='0.002',JAW_BAND_RULE='swept',OPEN_FRAC='0.3',ROBOT_FILE=str(ROB),PILE=str(pile),TARGET=str(i),CMD='grasp',GRASP_ONLY='1');m=dict(id=name,split=None,split_group=f'list26:seed_{seed:05d}',seed=seed,command='grasp',target_index=i,target_part=target,coverage=dict(overlaps_above_aabb=over,neighbors_35mm=near,radial_percentile=float(rad[i]),extents_mm=((b[i]-a[i])*1000).tolist(),thin_axis_abs_z=z,thin_extent_mm=thick*1000,pile_count=len(P)),pile=str(pile),accepted_record=entry,accepted_list_sha256=h,pile_sha256=sha(pile/'pile.json'),snapshot_sha256=sha(pile/'world.snapshot'),robot_sha256=ID['robot_sha256'],wheel_sha256=ID['wheel_sha256'],native_sha256=ID['native_sha256'],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),env=env,driver='edge_pinch.py followed by bs_run.py',status='generating',actual_images=False,trainer_load_tested=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 save(row/'manifest.json',m);env=dict(os.environ,**env);rc=calls(['edge_pinch.py',row/'plan.json'],env,row/'planning.log',100);m['plan_rc']=rc;m['status']='generation_failed';
 if rc==0 and json.loads((row/'plan.json').read_text())['status']=='ok':
  # Explicitly invoke dense_run directly: no orphan subprocess if the 35-min physics wall timeout fires.
  plan=json.loads((row/'plan.json').read_text());env.update({k:plan[k] for k in ('PILE_YAW_DEG','OFFX','OFFY','TILT_JSON')});m['driver']='dense_run.py with frozen plan.json';m['status']='generating';save(row/'manifest.json',m);rc=calls(['dense_run.py',row/'episode.npz'],env,row/'generation.log',2100);m['generation_rc']=rc;m['status']='generation_failed'
  if rc==0 and (row/'episode.npz').exists():
   with np.load(row/'episode.npz') as d:r=json.loads(str(d['result']));m.update(status='recorded',recording='episode.npz',recording_sha256=sha(row/'episode.npz'),original_behavior_pass=bool(r.get('grasp_pass')),frames=len(d['t']),controls=len(d['cmd']),goal_xy=r['env']['GOAL'],rigid_transform={k:r['env'][k] for k in ('OFFX','OFFY','PILE_YAW_DEG')})
 save(row/'manifest.json',m);print(name,m['status'],m.get('original_behavior_pass'),flush=True)
if __name__=='__main__':
 import legophys
 assert sha(legophys._native.__file__)==ID['native_sha256'] and sha(ROB)==ID['robot_sha256']
 zz=[]
 for job in jobs():
  if job[0]>0:break
  zz.append((len(json.loads((job[3]/'pile.json').read_text())['plan']),job))
 for _,job in sorted(zz,key=lambda y:y[0]):
  if time.time()>cutoff:break
  try:tryedge(job)
  except Exception:traceback.print_exc()
