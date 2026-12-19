"""Read-only FK on recorded commands and measured q. No simulation stepping or IK."""
import hashlib,json,sys
from pathlib import Path
import legophys
from legophys.robot_file import load
import numpy as np
from scipy.spatial.transform import Rotation as R
from descent_evidence import inspect


def analyze(d):
    prev=inspect(d); assert prev['id']=='I00052-s1892-b105-held-place'
    read=lambda f:json.loads((d/f).read_text()); m=read('manifest.json'); r=m['result']; decl=read('ordinary_place_command.json'); entry=prev['descent_entry']; dt=r['dt']; start=round(entry['t_s']/dt); end=round(prev['first_seat']['t']/dt)
    with open(legophys._native.__file__,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==m['native_sha256']
    w,robot=load(r['robot_file']); assert robot.sha256==m['robot_sha256']; grasp=robot.site('grasp'); assert grasp['link']==4
    with np.load(d/'episode.npz') as z,np.load(d/'pre_action_joints.npz') as p:
        ticks=p['obs_completed_ticks']; js=np.flatnonzero((ticks>=start)&(ticks<=end)); t=ticks[js]; links=z['links'][js,4]; b=z['bodies'][js,m['target'],:3]; cmd=z['cmd']; q=p['q_rad']; ff=p['servo_setpoint_after_ff_rad']; assert np.array_equal(q[t],z['q'][js]) and np.all(z['tick_phase'][start:end]=='place')
    k=np.arange(start,end+1); rot=lambda a:R.from_quat(np.roll(a[:,3:],-1,axis=1)); fk=lambda arr:np.array([w.arm_fk(a.tolist())[4] for a in arr]); actual=fk(q[k]); nom=fk(cmd[k-1]); applied=fk(ff[k-1]); a=actual[t-start]; assert np.max(abs(a[:,:3]-links[:,:3]))<1e-8 and np.max((rot(a).inv()*rot(links)).magnitude())<1e-7
    local=rot(a[:1]).inv().apply(b[:1]-a[:1,:3])[0]; goal=decl['xy_goal_m']; project=lambda x,offset:x[:,:3]+rot(x).apply(offset); site=lambda x:project(x,grasp['xyz_m']); obj=lambda x:project(x,local); s0=site(actual)[0]; obj0=b[0]; drop=entry['target_lowest_geometry_above_table_mm']+.5; n=int(drop/2); h=[v['height_m']*1000 for v in decl['descent_ik']]; print('frozen relative heights mm',len(h),h[0],h[-1],'execution site anchor mm',s0*1000,'drop/count',drop,n)
    print('Columns: completed tick, seconds; measured brick goal error/dZ vs first brick obs; nominal/after-FF/measured each: link4 Δxyz vs actual entry [mm], link4 angular difference vs actual entry [deg], grasp-site Δz vs actual entry [mm], rigid brick goal error/dZ vs first brick obs [mm]; actual-minus-nominal joint degrees')
    for tick in [start,11250,11430,11500,11517,11567,11650,11817,12034,12050,12384,end]:
        i=tick-start; ix=np.flatnonzero(t==tick); measured=None if not len(ix) else [np.linalg.norm(b[ix[0],:2]-goal)*1000,(b[ix[0],2]-obj0[2])*1000]; row=[]
        for x in [nom,applied,actual]:
            v=x[i:i+1]; o=obj(v)[0]; row.append(np.round([*((v[0,:3]-actual[0,:3])*1000),np.rad2deg((rot(actual[:1]).inv()*rot(v)).magnitude()[0]),(site(v)[0,2]-s0[2])*1000,np.linalg.norm(o[:2]-goal)*1000,(o[2]-obj0[2])*1000],3).tolist())
        print(tick,round(tick*dt,3),None if measured is None else np.round(measured,3).tolist(),*row,np.round(np.rad2deg(q[tick,:5]-cmd[tick-1,:5]),2).tolist())
    for name,x in [('nominal',nom),('applied',applied),('measuredFK',actual)]:
        sites=site(x); idx=np.argmax(sites[:,2]); print(name,'peak grasp-site rise mm, tick',1000*(sites[idx,2]-s0[2]),k[idx],'max site lateral excursion mm',1000*np.max(np.linalg.norm(sites[:,:2]-s0[:2],axis=1)))

if __name__=='__main__':analyze(Path(sys.argv[1]))
