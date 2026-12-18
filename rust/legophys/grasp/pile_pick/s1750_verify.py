"""Frame-exact 7D pile pose + arm replay, tick ledger energy, phase + 100 ms diagnostic windows.
Uses the reference untagged aggregate WorkEnergy accounting (substeps=False for ec70a6fd).
"""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np

src=Path(sys.argv[1]);from shard_f_stage_entry import enter
enter(src.parent,'verify')
if src.parent.parent.name=='F' and (src.parent.parent/'review_rotation.request').exists():
    import time
    with (src.parent/'verify_not_started_for_rotation.json').open('x') as pause:json.dump(dict(physics_ticks=0,reason='drain old post scheduler before replay starts'),pause)
    while True:time.sleep(10)
if src.parent.parent.name in ('C','F') and src.parent.parent.parent.name=='overnight-20261218':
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
prev_static=np.zeros_like(acc.W_static);prev_proj=np.zeros_like(acc.W_proj);prev_pair=0.;last_rest=[]
terminal_grip=('grasp_hold' in r and bool(r.get('grasp_pass')));hold_start=len(ph)
if terminal_grip:
    while hold_start>0 and ph[hold_start-1] in ('hold','rest'):hold_start-=1

def compare(k):
    db=np.abs(np.array(w.poses())-b[k]); errors[:]=np.maximum(errors,[np.linalg.norm(db[:,:3],axis=1).max()*1000,db[:,3:].max(),np.abs(np.array(w.joints())-q[k]).max(),np.abs(np.array(w.arm_poses())-links[k]).max()])

# Sensor readbacks only (no finite differences). State at index i is BEFORE cmd[i].
q_tick=np.empty((len(cmds)+1,6)); dq_tick=np.empty_like(q_tick)
q_tick[0]=w.joints(); dq_tick[0]=w.joint_velocities(); support_N={}
# Signed vertical impulse on neighbor from the named target during the final 100 ms of settle.
# Direct-pair bookkeeping, no geometry-based load claims; reference method A/f99190f.
assert tick[0]==0; compare(0); j+=1
for i,(c,k_) in enumerate(zip(cmds,ph),1):
    k=str(k_); p.control(w,c); acc.pre(w); w.step(1); acc.post(w)
    q_tick[i]=w.joints(); dq_tick[i]=w.joint_velocities()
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
    if i%50==0 or i==len(cmds):
        ds=(acc.W_static-prev_static)*1e6;dp=(acc.W_proj-prev_proj)*1e6;win.update(static_by_part_uJ=ds.tolist(),projection_by_part_uJ=dp.tolist(),part_pair_uJ=float((acc.W_pairs-prev_pair)*1e6));prev_static=acc.W_static.copy();prev_proj=acc.W_proj.copy();prev_pair=acc.W_pairs
    if (r.get('command')=='place' and k=='rest' and i>len(cmds)-round(1./w.dt)) or (terminal_grip and i>hold_start):
        iz={}
        for cr in (w.impulse_ledger()['last_native_interval'] or {}).get('pairs',[]):
            for own,other,sg in [('a','b',-1),('b','a',1)]:
                if cr[own].get('kind')=='pile' and cr[own].get('body_id')==target+1:
                    partner=cr[other]['kind'];iz[partner]=iz.get(partner,0.)+sg*float(cr['impulse_on_b_world_ns'][2])
        last_rest.append(dict(tick=i,vertical_impulses_Ns=iz))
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
if out['bit_exact_all']:
    src.with_name('component_windows.json').write_text(json.dumps(dict(width_ticks=50,duration_s=.1,diagnostic_only=True,windows=windows),separators=(',',':'))+'\n')
    if last_rest:
        force=sum(x['vertical_impulses_Ns'].get('static',0.) for x in last_rest)/(len(last_rest)*w.dt);weight=float(acc.M[target])*9.81
        dst='hold_support_ledger.json' if terminal_grip else 'postwithdrawal_support_ledger.json';fractions={partner:sum(x['vertical_impulses_Ns'].get(partner,0.) for x in last_rest)/(len(last_rest)*w.dt*weight) for partner in ('static','pile','arm')}
        src.with_name(dst).write_text(json.dumps(dict(target_index=target,exact_recording_sha256=out['sha256'],target_weight_N=weight,partner_vertical_fractions_of_weight=fractions,average_static_upward_force_N=force,static_fraction_of_weight=force/weight,rows=last_rest,semantics='Signed measured vertical impulse on named target during final hold/rest of GRASP or last second of PLACE after withdrawal. Static includes table/rim. Geometric cold-overlap query is not a force sensor.',diagnostic_only=True),separators=(',',':'))+'\n')
out['exact_replay_energy_wall_s']=time.monotonic()-verify_clock
out['initial_direct_signed_vertical_load_N']={str(key):value for key,value in support_N.items()};out['load_measurement']='0.4<t<=0.5 s; positive = target exerted upward average force on named neighbor, negative = neighbor supported target. Private diagnostic.'
src.with_suffix('.verify.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item())+'\n')
print(out['bit_exact_all'], summary['system_excess_uJ'],out['command_window_excess_uJ'],out['max_window'],flush=True)
