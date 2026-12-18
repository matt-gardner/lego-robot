"""Bounded compact-pile pilot; plan rank uses initial geometry only, not an outcome. No acceptance gate changes. No carry until real stable measured grip."""
from collect import *
from scipy.spatial import cKDTree

def rank():
 past={};attempted=set();fresh=[]
 for area in (root,root.parent/'D'):
  for f in area.glob('*/manifest.json'):
   m=json.loads(f.read_text());past.setdefault(m['seed'],set()).add(m['target']);
   if area==root:attempted.add(m['seed'])
 for batch in ('batch_1870-1909','batch_1910-1949'):
  a=piles/batch/'accepted.json';acc=json.loads(a.read_text());assert len(acc['gates'])==4
  for rec in acc['accepted']:
   pile=a.parent/rec['pile'];seed=int(pile.parent.name.split('_')[1]);
   if seed in attempted:continue
   j=json.loads((pile/'pile.json').read_text());n=len(j['plan']);fresh.append((n,seed,str(a),rec))
 out=[]
 for n,seed,a0,rec in sorted(fresh):
  a=Path(a0);pile=a.parent/rec['pile'];pj,P,txt=load(pile);wp=world_points(P,[shape_points(x) for x in txt]);pool=[]
  for k,w in enumerate(wp):
   part=pj['plan'][k]['part_id'];brick=part.startswith(('3004','3010','3622','3005'));up=quat_rot(P[k,3:])[2,2];lo,hi=w.min(0),w.max(0)
   if k in past.get(seed,set()) or not brick or abs(up)<.97 or not is_top(wp,k) or (hi-lo)[2]<.008:continue
   # 5 mm Cartesian probe sizes use same 8mm footprint clearance as held planner; favor tangential arcs over inward/outward dead ends.
   others=np.vstack([q for h,q in enumerate(wp) if h!=k]);others=others[others[:,2]>-.002];tree=cKDTree(others[:,:2]);rad=np.linalg.norm(w[:,:2]-P[k,:2],axis=1).max();direction=P[k,:2]-np.vstack(wp)[:,:2].mean(0);direction/=max(1e-12,np.linalg.norm(direction));tang=np.array([-direction[1],direction[0]]);candidates=[]
   for length in (.02,.03,.04,.05,.06):
    for deg in (-30,-15,0,15,30):
     th=np.deg2rad(deg)
     for sign in (-1,1):
      xy=P[k,:2]+length*(sign*tang*np.cos(th)+direction*np.sin(th));clear=float(tree.query(xy)[0])-rad
      if clear>.008 and np.max(np.abs(xy))+rad+.006<.395:candidates.append((length,-clear,xy.tolist()))
   if not candidates:continue
   near,neg,xy=min(candidates);score=near*60+abs(lo[2]+.003)*70+abs((hi-lo)[2]-.0118)*180+n*.001;pool.append(dict(score=float(score),seed=seed,target=k,part=part,parts=n,initial_tangential_clear_landing_hint_m=xy,initial_shift_hint_m=near,initial_clearance_hint_m=-neg,accepted_list=a0,accepted_record=rec,pile=str(pile),split=pj.get('split')))
  if pool:out.append(min(pool,key=lambda x:x['score']))
 return sorted(out,key=lambda x:x['score'])

def generate(proposals):
 assert sha(wheel)=='284581ad2ada2ae0dd1a5f3cc214784ffa54827513f9a55622160073c0b92644' and sha(legophys._native.__file__)=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042' and sha(robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176' and 'profile=exact' in legophys.CONFIG
 os.nice(10);count=0
 for plan in proposals:
  if time.time()>=cut or count>=3:return
  if shutil.disk_usage(root).free<40e9 or int(Path('/sys/fs/cgroup/memory.current').read_text())>3.1e9 or os.getloadavg()[0]>.65*len(os.sched_getaffinity(0)):return
  a=Path(plan['accepted_list']);rec=plan['accepted_record'];pile=Path(plan['pile']);seed=plan['seed'];T=plan['target'];prior=[read.parent for read in root.glob('G*/manifest.json') if json.loads(read.read_text())['seed']==seed];
  if prior:continue
  aid=f'Gcompact-s{seed}-b{T}-grasp';dest=root/aid;dest.mkdir();ee=dict(env,PILE=str(pile),TARGET=str(T),CMD='grasp',R_TARGET='.225',GOAL_DIST='.09',GRASP_ONLY='1');m=dict(attempt_id=aid,command='grasp',seed=seed,split=plan['split'],split_group=f'list26:seed_{seed}',part=plan['part'],target=T,pile=str(pile),source_base='22de720',accepted_list=str(a),accepted_sha256=sha(a),accepted_record=rec,pile_sha256=sha(pile/'pile.json'),snapshot_sha256=sha(pile/'world.snapshot'),wheel_sha256=sha(wheel),native_sha256=sha(legophys._native.__file__),robot_sha256=sha(robot),env=ee,source_camera_policy=source,planning_hint=plan,started=now(),status='generating',actual_images=False,trainer_load_test=False,input_ready=False);save(dest/'manifest.json',m);count+=1
  with (dest/'generation.log').open('x') as log:
   try:rc=subprocess.run([sys.executable,'-u',str(tools/'s1750_radial.py'),str(dest/'episode.npz')],cwd=tools,env=os.environ|ee,stdout=log,stderr=subprocess.STDOUT,timeout=1100).returncode;m.update(returncode=rc,status='recorded' if rc==0 and (dest/'episode.npz').is_file() else 'no_recording')
   except subprocess.TimeoutExpired:m.update(status='probe_timeout')
  if m['status']=='recorded':
   with np.load(dest/'episode.npz') as z:m['result']=json.loads(str(z['result']));m['recording_sha256']=sha(dest/'episode.npz')
  m['generation_ended']=now();save(dest/'manifest.json',m);print(aid,m['status'],flush=True)
  if m.get('result',{}).get('grasp_pass') and time.time()<cut:
   from post import run as analysis
   from hold_support import audit
   motion=analysis('s1750_motion.py',[dest/'episode.npz'],dest,'grasp_prefix_check.log');j=json.loads((dest/'episode.motion.json').read_text()) if motion==0 else {}
   if j.get('from_hold_onset_through_last_observation',{}).get('jaw_frame_max_mm',100)<=2 and audit(dest,m)['passes'] and time.time()<cut:
    row=root/aid.replace('grasp','held-place');
    with (root/(row.name+'.log')).open('x') as log:subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(dest/'episode.npz'),str(row)],cwd=tools,stdout=log,stderr=subprocess.STDOUT)
if __name__=='__main__':
 if '--run' in sys.argv:generate(json.loads((root/'place_pilot_candidates_v2.json').read_text())['ranked'])
 else:
  plans=rank();f=root/'place_pilot_candidates_v2.json';assert not f.exists();save(f,dict(created=now(),method='initial geometry hints for fresh named bodies on compact accepted piles; not a declared action goal. Actual destination and face frozen only from successful measured hold.',ranked=plans));print([(x['seed'],x['target'],x['part'],x['parts'],x['initial_shift_hint_m']) for x in plans[:8]])
