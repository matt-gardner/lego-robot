"""One direct radial attempt on 59, following dense-four s1750_radial, with early stale-target/empty-close exit."""
import json,math,os,runpy,sys,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P)); import pile_pick as p, smooth_servo
from push_try import load
out=Path(sys.argv[1]);pj,poses,texts=load(os.environ['PILE']);T=59;assert pj['plan'][T]['part_id']=='925p0h';wp=p.world_points(poses,[p.shape_points(s) for s in texts]);a=(wp[T].max(0)+wp[T].min(0))[:2]/2;v=a-np.vstack(wp)[:,:2].mean(0);yd=math.degrees(math.pi-math.atan2(v[1],v[0]));yaw=math.radians(yd);cs,sn=math.cos(yaw),math.sin(yaw);o=np.array([.235,0])-np.array([[cs,-sn],[sn,cs]])@a;os.environ.update(TARGET='59',PILE_YAW_DEG=repr(yd),OFFX=repr(float(o[0])),OFFY=repr(float(o[1])),CMD='grasp',GRASP_ONLY='1',GOAL='.17,-.16');log=[];base=None;t0=time.monotonic();
def note(w,stage,reason=None):
 global base
 xyz=np.asarray(w.poses())[T,:3];base=xyz.copy() if base is None else base;dx=float(np.linalg.norm(xyz-base)*1000);rows=[list(c[:2]) for c in w.current_arm_contacts() if int(c[1])==T+1];r=dict(stage=stage,t=w.time,wall_s=time.monotonic()-t0,target_displacement_mm=dx,contacts=rows,reason=reason);log.append(r);out.with_suffix('.probe.json').write_text(json.dumps(dict(transform=[yd,*o],log=log),indent=1)+'\n');print(r,flush=True);return dx,rows
old=smooth_servo.SmoothServo.path;hold=smooth_servo.SmoothServo.hold
def wrap(self,*args,**kw):
 res=old(self,*args,**kw);d,_=note(self.w,'motion_end');
 if self.w.time<=3.001 and d>6:raise SystemExit('target no longer at planned approach')
 return res
def wh(self,*args,**kw):
 if base is None:note(self.w,'initial')
 res=hold(self,*args,**kw);d,c=note(self.w,'hold_end');
 if self.w.time<.501 and d>3:raise SystemExit('initial placement displaced target')
 if abs(self.w.time-5.8)<.001 and not c:raise SystemExit('no jaw contact with target after close')
 return res
smooth_servo.SmoothServo.path=wrap;smooth_servo.SmoothServo.hold=wh;sys.argv=['dense_run.py',str(out)];runpy.run_path(str(P/'dense_run.py'),run_name='__main__')
