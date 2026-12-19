"""Frame-exact 7D pile pose + arm replay, tick ledger energy, phase + 100 ms diagnostic windows.
Uses the reference untagged aggregate WorkEnergy accounting (substeps=False for ec70a6fd).
"""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np

src=Path(sys.argv[1])
assert src.parent.parent.name=='H-continuous-001' and src.parent.parent.parent.name=='day-20261218'
if src.parent.parent.name=='H-continuous-001' and src.parent.parent.parent.name=='day-20261218':
    # Cooperating positive-priority and ordinary replay lanes must never replay or overwrite the same immutable recording twice.
    import fcntl
    _lock=src.with_suffix('.verify.lock').open('a');fcntl.flock(_lock,fcntl.LOCK_EX)
    if src.with_suffix('.verify.json').exists():
        prev=json.loads(src.with_suffix('.verify.json').read_text());assert prev['sha256']==hashlib.sha256(src.read_bytes()).hexdigest();print('Reusing completed immutable exact replay receipt:',src);sys.exit(0)
import time
verify_clock=time.monotonic()
d=np.load(src,allow_pickle=False); r=json.loads(str(d['result']))
for k,v in r['env'].items():
    if v is None: os.environ.pop(k,None)
    else: os.environ[k]=v
os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file'])
import legophys,pile_pick as p
sys.path.insert(0,str(p.HERE.parents[1]/'fasttests'))
from work_energy_window import WorkEnergy
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
robot_sha=sha(p.ROBOT); native_sha=sha(legophys._native.__file__)
assert robot_sha=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176'
assert native_sha=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042'
assert 'profile=exact' in legophys.CONFIG and 'STICK_R1=1' in legophys.CONFIG and r['legophys_config']==legophys.CONFIG
w,*_=p.build(); assert w.dt==0.002
q=d['q']; b=d['bodies']; links=d['links']; tick=np.rint(d['t']/w.dt).astype(int); ph=d['tick_phase']; cmds=d['cmd']; assert len(ph)==len(cmds)
target=int(d['target']); mask=np.arange(b.shape[1])!=target
errors=np.zeros(4); vmax=(0.,None,None,None); acc=WorkEnergy(w); phases={}; windows=[]; j=0

def compare(k):
    db=np.abs(np.array(w.poses())-b[k]); errors[:]=np.maximum(errors,[np.linalg.norm(db[:,:3],axis=1).max()*1000,db[:,3:].max(),np.abs(np.array(w.joints())-q[k]).max(),np.abs(np.array(w.arm_poses())-links[k]).max()])

# Sensor readbacks only (no finite differences). State at index i is BEFORE cmd[i].
q_tick=np.empty((len(cmds)+1,6)); dq_tick=np.empty_like(q_tick)
q_tick[0]=w.joints(); dq_tick[0]=w.joint_velocities(); support_N={}; phase_touch={};jaw_min=float(q_tick[0,5]);jaw_max=jaw_min;opposed=0
# Signed vertical impulse on neighbor from the named target during the final 100 ms of settle.
# Direct-pair bookkeeping, no geometry-based load claims; reference method A/f99190f.
assert tick[0]==0; compare(0); j+=1
from day_h_native import Native
native=Native(ph,target)
transmission=None
if src.parent.name=='H-c001-1955-push':
    from h_push_transmission import Transmission, RECORDING
    assert sha(src)==RECORDING and target==68
    transmission=Transmission(target)
for i,(c,k_) in enumerate(zip(cmds,ph),1):
    k=str(k_); p.control(w,c); acc.pre(w); w.step(1); acc.post(w);native.observe(w,acc)
    if transmission is not None: transmission.observe(i,w.impulse_ledger()['last_native_interval']['pairs'])
    q_tick[i]=w.joints(); dq_tick[i]=w.joint_velocities()
    jaw_min=min(jaw_min,float(q_tick[i,5]));jaw_max=max(jaw_max,float(q_tick[i,5]));seen={int(link) for link,body,*_ in w.current_arm_contacts() if body==target+1};opp={4,5}<=seen;opposed+=int(opp); phdiag=phase_touch.setdefault(k,dict(ticks=0,any_named_ticks=0,jaw_named_ticks=0,opposed_ticks=0));phdiag.update(ticks=phdiag['ticks']+1,any_named_ticks=phdiag['any_named_ticks']+int(bool(seen)),jaw_named_ticks=phdiag['jaw_named_ticks']+int(bool(seen & {4,5})),opposed_ticks=phdiag['opposed_ticks']+int(opp),last_named_links=sorted(seen));
    if 200<i<=250:
        for contact in w.impulse_ledger()['last_native_interval']['pairs']:
            a,z=contact['a'],contact['b'];
            if a['kind']!='pile' or z['kind']!='pile':continue
            ai,zi=a['body_id']-1,z['body_id']-1;imp=contact['impulse_on_b_world_ns'][2]/.1
            if ai==target:support_N[zi]=support_N.get(zi,0.)+imp
            if zi==target:support_N[ai]=support_N.get(ai,0.)-imp
    t,de,work,_,_=acc.per_tick[-1]; phases.setdefault(k,[]).append((de,work));
    if (i-1)%50==0: windows.append(dict(t_start_s=(i-1)*w.dt,t_end_s=t,excess_uJ=0.,phases=[]))
    win=windows[-1]; win['t_end_s']=t; win['excess_uJ']+=(de-work)*1e6
    if k not in win['phases']: win['phases'].append(k)
    speed=np.linalg.norm(np.asarray(w.velocities())[mask,:3],axis=1); si=int(speed.argmax())
    if speed[si]>vmax[0]: vmax=(float(speed[si]),int(np.flatnonzero(mask)[si]),k,t)
    if j<len(tick) and tick[j]==i: compare(j); j+=1
    if i%1000==0: print('tick',i,'/',len(ph),flush=True)
assert j==len(tick)
if np.all(errors==0):
    assert np.array_equal(q_tick[tick],q) and np.isfinite(dq_tick).all()
    dst=src.with_suffix('.proprio.npz')
    if not dst.exists(): np.savez_compressed(dst,joint_q_rad=q_tick,joint_qdot_rad_s=dq_tick,obs_to_tick=tick,previous_control_index=np.arange(len(cmds)+1,dtype=np.int64)-1,dt_s=w.dt)
summary=acc.report(); phase_excess={k:float(np.diff(np.sum(v,axis=0)[::-1])[0]*1e6) for k,v in phases.items()}
out=dict(run=src.name,sha256=sha(src),native_sha256=native_sha,robot_sha256=robot_sha,pile_sha256=sha(p.PILE/'pile.json'),config=legophys.CONFIG,dt=w.dt,env=r['env'],command_outcome=r,frames=j,pose_xyz_max_mm=errors[0],quat_max_abs=errors[1],joints_max_abs=errors[2],links_max_abs=errors[3],bit_exact_all=bool(np.all(errors==0)),max_neighbor_speed_m_s=vmax,energy_whole=summary,phase_excess_uJ=phase_excess,command_window_excess_uJ=sum(v for k,v in phase_excess.items() if k in ('view','hold','reorient','transport','place','push')),window_width_s=.1,flagged_100ms_gt_1uJ=[x for x in windows if x['excess_uJ']>1],max_window=max(windows,key=lambda x:x['excess_uJ']))
out['physical_contact_check']=dict(phase=phase_touch,measured_jaw_minmax_rad=[jaw_min,jaw_max],commanded_jaw_unique_rad=np.unique(cmds[:,5]).tolist(),opposed_named_ticks_total=opposed)
out['exact_replay_energy_wall_s']=time.monotonic()-verify_clock
out['initial_direct_signed_vertical_load_N']={str(key):value for key,value in support_N.items()};out['load_measurement']='0.4<t<=0.5 s; positive = target exerted upward average force on named neighbor, negative = neighbor supported target. Private diagnostic.'
out['all_100ms_windows']=windows
out['static_work_by_part_uJ']=(acc.W_static*1e6).tolist();out['projection_work_by_part_uJ']=(acc.W_proj*1e6).tolist();out['closure_residual_max_by_part_uJ']=(acc.res_max*1e6).tolist()
from shard_c_collect import save
if transmission is not None: transmission.save(src.with_name('push_transmission_v1.npz'),out['bit_exact_all'])
save(src.with_name('native_diagnostics.json'),dict(recording_sha256=out['sha256'],bit_exact=out['bit_exact_all'],**native.report(w,acc)))
save(src.with_suffix('.verify.json'),json.loads(json.dumps(out,default=lambda x:x.item())))
print(out['bit_exact_all'], summary['system_excess_uJ'],out['command_window_excess_uJ'],out['max_window'],flush=True)
