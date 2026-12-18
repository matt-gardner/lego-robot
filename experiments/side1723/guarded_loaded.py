"""Run one preselected loaded brick from the intact pile. Stop a stale target before descent, or an empty close. Neighbor motion alone never stops a trial."""
from pathlib import Path
import sys,os,runpy,json,time
import numpy as np
plan=Path(sys.argv[1]);out=Path(sys.argv[2]);rec=json.loads(plan.read_text());T=int(rec['target']);assert (T,rec['part']) in ((54,'3067ap08'),(22,'3004p20'),(51,'4168'),(82,'3334'),(70,'3684a'),(55,'3010pzb'),(69,'3010p75'));assert rec['status']=='ok';os.environ.update({k:str(rec[k]) for k in ('TILT_JSON','PILE_YAW_DEG','OFFX','OFFY')});os.environ.update(TARGET=str(T),GRASP_ONLY='1',GOAL='.17,-.16');P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import smooth_servo
if T in (70,55):
 import pick_plan
 assert not out.exists();os.environ.update(GRASP_ONLY='0',REORIENT=('1' if T==70 else '0'),GOAL='.17,-.16');pick_plan.goal_candidates=lambda *args,**kwargs:[]  # once declared, never substitute another XY
 out.with_suffix('.frozen.json').write_text(json.dumps(dict(goal_xy_m=[.17,-.16],reorient=T==70,orientation='same original up-face within 5 degrees of world up',final_xy_tolerance_mm=10,final_height_tolerance_mm=1,goal_retarget_allowed=False),indent=2)+'\n')
old=smooth_servo.SmoothServo.__init__;start=time.monotonic();
def init(self,w,q0=None,on_tick=None):
 orig=np.array(w.poses());loads=([a['on_index'] for a in json.loads((out.parent/'loads.json').read_text()) if a['index']==82] if T==82 else {54:(61,62,86),22:(43,),51:(58,65),70:(78,),55:(71,68),69:()}[T]);check=[0];log=[]
 def tick():
  on_tick();check[0]+=1
  if check[0]%50:return
  t=float(w.time);b=np.array(w.poses());dx=np.linalg.norm(b[:,:3]-orig[:,:3],axis=1)*1000; contacts=[list(c[:2]) for c in w.current_arm_contacts() if int(c[1])==T+1];reason=None
  if t<=3.001 and dx[T]>4:reason='target moved >4 mm before descent; planned grasp stale'
  if abs(t-5.8)<.001 and not contacts:reason='no target contact at end of close'
  if T in (51,82) and abs(t-5.8)<.001 and not any({4,5}.issubset({int(x[0]) for x in c}) for c in [contacts]+[a['target_contacts'] for a in log if a['t']>=5.4]):reason='no observed opposed jaw contacts on named mast during close hold'
  log.append(dict(t=t,target_mm=dx[T],load_mm={k:dx[k] for k in loads},max_other_mm=float(np.delete(dx,T).max()),target_contacts=contacts,wall_s=time.monotonic()-start,stop_reason=reason));out.with_suffix('.probe.json').write_text(json.dumps(log,indent=1)+'\n');
  if reason:raise SystemExit(reason)
 return old(self,w,q0=q0,on_tick=tick)
smooth_servo.SmoothServo.__init__=init;sys.argv=['dense_run.py',str(out)];runpy.run_path(str(P/'dense_run.py'),run_name='__main__')
