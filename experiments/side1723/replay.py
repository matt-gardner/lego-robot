"""Independent exact recorded-state replay and pairwise support evidence, not an energy estimator."""
import sys, os, json, hashlib, collections, math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'; sys.path.insert(0,str(P)); path=Path(sys.argv[1]); d=np.load(path); r=json.loads(str(d['result'])); T=int(d['target']);
for k,v in r['env'].items():
 if v is not None: os.environ[k]=v
 else: os.environ.pop(k,None)
os.environ['PILE']=r['pile']; os.environ['TARGET']=str(T); import pile_pick as pp,legophys
sha=lambda p: hashlib.file_digest(open(p,'rb'),'sha256').hexdigest(); assert r['legophys_config']==legophys.CONFIG and sha(pp.ROBOT)==r['robot_sha256']; w,robot,pile,texts,_=pp.build();
B,L,Q,t,cmd,ph=(d[k] for k in ('bodies','links','q','t','cmd','tick_phase')); ref={round(x/w.dt):i for i,x in enumerate(t)}; n=0; dev=dict(body_pose=0.,link_pose=0.,joint=0.); sup=collections.defaultdict(float); force_samples=0; first_arm=None
tail=[];hold_idx=np.flatnonzero(ph=='hold');tail_start=int(hold_idx[0]) if len(hold_idx) else len(cmd)+1; static_connected=[]; keyname=lambda ep:(ep['kind'],int(ep['body_id'])-1 if ep['kind']=='pile' else int(ep.get('link_id',-1)) if ep['kind']=='arm' else -1)
for i in range(len(cmd)+1):
 if i in ref:
  k=ref[i]; n+=1
  for key,actual,expected in [('body_pose',w.poses(),B[k]),('link_pose',w.arm_poses(),L[k]),('joint',w.joints(),Q[k])]:dev[key]=max(dev[key],float(np.max(np.abs(np.asarray(actual)-expected))))
 if i==len(cmd):break
 measure=0.4-1e-8<=w.time<0.5-1e-8
 if measure and not force_samples:w.configure_impulse_ledger(True)
 elif force_samples and not measure and force_samples==round(.1/w.dt):w.configure_impulse_ledger(False);force_samples+=1
 if i==tail_start:w.configure_impulse_ledger(True)
 pp.control(w,cmd[i]);w.step(1)
 if measure:
  force_samples+=1
  for row in w.impulse_ledger(body_id=T+1)['last_native_interval']['pairs']:
   a,b=row['a'],row['b']; sign=1 if a.get('kind')=='pile' and a['body_id']==T+1 else -1; other=b if sign==1 else a
   idx=other.get('body_id'); key=(other['kind'],idx-1 if other['kind']=='pile' else -1);sup[key]+=sign*row['impulse_on_b_world_ns'][2]
  if w.current_arm_contacts() and first_arm is None:first_arm=w.time
 if i>=tail_start:
  forces=collections.defaultdict(float); adj=collections.defaultdict(set); target=('pile',T); static=('static',-1)
  for row in w.impulse_ledger()['last_native_interval']['pairs']:
   a,b=keyname(row['a']),keyname(row['b']); f=np.asarray(row['impulse_on_b_world_ns'])/w.dt
   if np.linalg.norm(f)<=1e-8:continue
   if a==target:forces[b]+=float(-f[2])
   if b==target:forces[a]+=float(f[2])
   if a[0]!='arm' and b[0]!='arm':adj[a].add(b);adj[b].add(a)
  seen={target}; queue=[target]
  while queue:
   for child in adj[queue.pop()]-seen:seen.add(child);queue.append(child)
  static_connected.append(static in seen);tail.append(forces)
rows=[dict(kind=k[0],index=k[1],part=pile['plan'][k[1]]['part_id'] if k[0]=='pile' else None,upward_N_on_other=val/.1) for k,val in sorted(sup.items())];
receipt=dict(case=path.name,frames_checked=n,frames_recorded=len(t),ticks=len(cmd),profile=legophys.CONFIG,max_abs_component_dev=dev,exact=not any(dev.values()) and n==len(t),support_observation_s=[.4,.5],arm_contacts_in_support_window=first_arm,pair_forces=rows,recording_sha=sha(path),pile_json_sha=sha(pp.PILE/'pile.json'),robot_sha=sha(pp.ROBOT),native_sha=sha(legophys._native.__file__),wheel_sha=sha(next(Path('/mnt/dockyard/lego-robot/outputs/exact-release-ec70a6fd/wheels').glob('*.whl'))),engine_commit='ec70a6fd5be19fabed626e5bcf2c9422d52c4c0c',planner_commit='a3fdb98efba183e6033f242004d8521ad010094e',transform=dict(pile_to_world_xy=[float(r['env'][k]) for k in ('OFFX','OFFY')],yaw_deg=float(r['env']['PILE_YAW_DEG']),z=0.0)); path.with_suffix('.replay.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if tail:
 partners=sorted(set().union(*(s.keys() for s in tail))); forces={k:np.array([s.get(k,0.) for s in tail]) for k in partners}; period=round(.1/w.dt)
 data=[dict(kind=k[0],index=k[1],part=pile['plan'][k[1]]['part_id'] if k[0]=='pile' else None,contact_ticks=sum(k in s for s in tail),mean_vertical_N_on_target=float(f.mean()),minimum_N=float(f.min()),maximum_N=float(f.max()),endpoint_N=float(f[-1]),mean_N_per_100ms=[float(f[j:j+period].mean()) for j in range(0,len(f),period)]) for k,f in forces.items()];arm=sum(row['mean_vertical_N_on_target'] for row in data if row['kind']=='arm');staticdirect=forces.get(('static',-1),np.zeros(len(tail)));verdict=None
 if receipt['exact'] and not any(static_connected) and arm>0:verdict=True
 elif receipt['exact'] and np.all(staticdirect[-period:]>1e-4):verdict=False
 res=dict(held_off_support=verdict,method='Nonzero contact-impulse graph (force norm >1e-8 N); ignore arm edges, test whether pile component connects to static. Positive Fz acts upward on target. Null = unresolved.',exact_replay=receipt['exact'],window_s=[tail_start*w.dt,len(cmd)*w.dt],ticks=len(tail),ticks_nonarm_path_to_static=int(sum(static_connected)),endpoint_nonarm_path_to_static=static_connected[-1],direct_partners=data,initial_support_forces=rows,recording=path.name)
 resultfile=path.parent/'endpoint_support_audit.json' if T==82 else path.with_suffix('.endpoint_support.json');resultfile.write_text(json.dumps(res,indent=2)+'\n');print(resultfile,verdict)
