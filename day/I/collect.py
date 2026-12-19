"""Day I: bounded append-only batches, independent of all overnight schedules."""
from pathlib import Path
import sys, os, time, subprocess, datetime, json, hashlib, shutil, traceback, fcntl
repo=Path(__file__).resolve().parents[2];tools=repo/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(tools));base=Path('/mnt/dockyard/lego-robot-data');root=base/'outputs/day-20261218/I';piles=base/'lego-canonical/piles-rust-v13-0616-list26';wheel=next(Path('/mnt/dockyard/lego-robot/outputs/exact-release-ec70a6fd/wheels').glob('*.whl'));robot=base/'outputs/dense-pick/scan/robot-6d84c235.json'
env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',LP_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LEGOPHYS_PROFILE='exact',LEGOPHYS_STICK_R1='1',ARM_DT='0.002',JAW_BAND_RULE='swept',OPEN_FRAC='0.3',ROBOT_FILE=str(robot));os.environ.update(env);os.environ.setdefault('SHARD_C_RENDER','/tmp/shard-i-render/rust/legophys/grasp/pile_pick/pp_render.py')
import numpy as np, legophys
from push_try import load,is_top
from pile_pick import world_points,shape_points,quat_rot
sha=lambda p: hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def save(p,o):
 tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
continuous=os.environ.get('DAY_I_CONTINUOUS')=='1';history_root=root
if continuous:
 root=history_root/'continuous-001';root.mkdir(exist_ok=True)
cut=float('inf') if continuous else datetime.datetime(2026,12,19,0,tzinfo=datetime.timezone.utc).timestamp()
cam=dict(lookat=[.205,0,.01],distance=.40,azimuth=145,elevation=-72);source=dict(camera=cam,width=256,height=192,source_frame=0,source_camera='external',source_time_s=0,policy='fixed before actions; require measured visible object and visible destination center on table')
def run():
 assert sha(wheel)=='284581ad2ada2ae0dd1a5f3cc214784ffa54827513f9a55622160073c0b92644' and sha(legophys._native.__file__)=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042' and sha(robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176' and 'profile=exact' in legophys.CONFIG
 lock=(root/'generation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 old=base/'outputs/overnight-20261218';used={};rows={};done=set();visits={};blocked=set()
 if continuous:
  # Fail closed if either the central frozen-20 manifest or local validation reservations are absent.
  frozen=json.loads((base/'outputs/validation-next20-20261218/manifest.json').read_text());assert frozen['complete'] and len(frozen['entries'])==20
  done.update(frozen['excluded_from_training_seeds']);done.update(int(v.split('_')[-1]) for v in json.loads((history_root/'validation-intake/family-exclusions.json').read_text())['families'])
 blocked=done.copy()
 for f in [*old.glob('*/*/manifest.json'),*(history_root.glob('I*/manifest.json') if continuous else []),*root.glob('I*/manifest.json')]:
  m=json.loads(f.read_text());t=m.get('target',m.get('target_index'));s=m.get('seed')
  if isinstance(t,int):used.setdefault(s,set()).add(t)
  if f.parent.parent in (root,history_root):
   done.add(s)
   if m.get('command')!='place' or m.get('collection_intent')=='place':visits[s]=visits.get(s,0)+1
 for start in (1830,1870,1910):
  a=piles/f'batch_{start}-{start+39}'/'accepted.json';acc=json.loads(a.read_text());assert len(acc['gates'])==4 and 'post_accept' in acc['gates'][3]
  for rec in acc['accepted']:
   seed=int(Path(rec['pile']).parent.name.split('_')[1]);assert start<=seed<start+40;rows[seed]=a,rec
 # Keep ascending accepted seeds inside each 40-seed window, but service the
 # least-covered window first. Thus a slow dense batch can't monopolize the range.
 order={s:i for i,s in enumerate(sorted(rows))};batches=[[s for s in sorted(rows) if lo<=s<lo+40 and s not in done] for lo in (1830,1870,1910)];seen=[sum(lo<=s<lo+40 for s in done) for lo in (1830,1870,1910)];queue=[]
 while any(batches):
  g=min((g for g in range(3) if batches[g]),key=lambda g:(seen[g],g));queue.append(batches[g].pop(0));seen[g]+=1
 if continuous:
  # Prefer never-attempted piles. Next sweep reuses only the pile, NEVER a named body.
  queue.extend(sorted((s for s in rows if s in done and s not in blocked),key=lambda s:(visits.get(s,0),s)))
 n=0
 for seed in queue:
  i=order[seed]
  if seed in blocked or (not continuous and seed in done):continue
  if time.time()>=cut or n>=12:return
  if shutil.disk_usage(root).free<40e9:raise RuntimeError('disk guard')
  mix=None
  if continuous:
   from task_mix import choose_task
   intent,mix=choose_task(json.loads((root/'progress.json').read_text()))
   if intent!='place':raise RuntimeError('continuous PLACE-only gate: coordinator release required')
   if intent=='place':
    from native_carry import next_carry
    if next_carry(blocked=blocked,eligible=set(rows)):
     n+=1;continue
   cmd='grasp' if intent=='place' else intent  # acquisition motor program, not a second demonstration
  else:intent=cmd=('grasp','view','push','grasp','view','push')[i%6]
  a,rec=rows[seed];pile=a.parent/rec['pile'];pj,P,txt=load(pile);wp=world_points(P,[shape_points(t) for t in txt]);choices=[]
  for k,w in enumerate(wp):
   if k in used.get(seed,set()) or not is_top(wp,k):continue
   lo,hi=w.min(0),w.max(0);span=hi-lo;h=span[2];part=pj['plan'][k]['part_id'];clutter=int((np.linalg.norm(P[:,:2]-P[k,:2],axis=1)<.035).sum());r=np.linalg.norm(P[k,:2]-P[:,:2].mean(0));_,axes=np.linalg.eigh(np.cov(w[:,:2].T));short,long=np.sort(np.ptp(w[:,:2]@axes,axis=0));upright=quat_rot(P[k,3:])[2,2];brick=part.startswith(('3004','3010','3622','3005'));score=14*brick+2*abs(upright)-abs(h-.0118)*360-min(abs(lo[2]+.003),.04)*72-abs(clutter-3)*.33-abs(short-.010)*75
   if cmd=='view':score=min(long,.050)*100+h*30+min(clutter,4)*.3
   if cmd=='push':score=-abs(long-.020)*120-abs(h-.011)*180-abs(lo[2]+.003)*250-min(clutter,5)*.24+r*5
   choices.append((score,k))
  pre={};selection=None
  if continuous and intent=='place':
   from prebind_place import RULE as selection_policy,choose as select_unbound
   start=now();sid=f'I{i:05d}-s{seed}-selection-{time.time_ns()}';selection=root/'checkpoints'/'prebind-v1'/sid;selection.mkdir(parents=True,exist_ok=False)
   reg=dict(selection_id=sid,selection_policy=selection_policy,started=start,seed=seed,command='place',collection_intent='place',split=pj.get('split'),split_group=f'list26:seed_{seed}',pile=str(pile),accepted_list=str(a),accepted_sha256=sha(a),accepted_record=rec,pile_sha256=sha(pile/'pile.json'),snapshot_sha256=sha(pile/'world.snapshot'),robot_sha256=sha(robot),native_sha256=sha(legophys._native.__file__),target=None,part=None,already_used_targets=sorted(used.get(seed,set())),eligible_targets=[k for _,k in choices]);save(selection/'intent.json',reg)
   T,pre,swept=select_unbound(P,txt,wp,choices);save(selection/'routes.json',swept);hint=dict(swept=swept,selection_id=sid,selection_policy=selection_policy);angle=None
   if T is None:
    dest=root/(sid+'-unbound');dest.mkdir();m=reg|dict(attempt_id=dest.name,status='unbound_no_checked_route',held_outcome='prebind_no_route',generation_ended=now(),stage='finished',mix_decision=mix);save(dest/'manifest.json',m);save(selection/'binding.json',dict(attempt_id=dest.name,target=None,route_sha256=sha(selection/'routes.json')));n+=1;continue
   assert T in reg['eligible_targets'] and T not in used.get(seed,set())
  else:
   if not choices:continue
   from fresh_plan import choose
   T,angle,hint=choose(wp,choices,cmd)
  if cmd=='grasp' and selection is None:
   from swept_grasp import choose as choose_swept
   T,pre,swept=choose_swept(P,txt,pj,wp,choices,T);hint.update(swept=swept)
  part=pj['plan'][T]['part_id'];aid=f'I{i:05d}-s{seed}-b{T}-{cmd}';dest=root/aid;ee=dict(env,PILE=str(pile),TARGET=str(T),CMD=cmd,R_TARGET={'grasp':'.225','view':'.215','push':'.20'}[cmd],GOAL_DIST='.09')
  if cmd=='push':ee.update(DIR_DEG=str(angle),DIST_MM='27',TIP_BELOW_MM='7')
  if cmd=='grasp':ee.update(pre,GRASP_ONLY='1')
  if time.time()>=cut:return
  place_row=None
  if intent=='place':
   # The acquired hold belongs to one preselected PLACE attempt. Keep the
   # exact acquisition episode/grade, but never export it as a standalone GRASP.
   place_row=root/aid.replace('-grasp','-held-place');place_row.mkdir();dest=place_row/'acquisition'
  dest.mkdir();n+=1;m=dict(attempt_id=aid,command=cmd,seed=seed,split=pj.get('split'),split_group=f'list26:seed_{seed}',part=part,target=T,pile=str(pile),source_base='5f7148e',collector_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),initial_geometry_hint=hint,accepted_list=str(a),accepted_sha256=sha(a),accepted_record=rec,pile_sha256=sha(pile/'pile.json'),snapshot_sha256=sha(pile/'world.snapshot'),wheel_sha256=sha(wheel),native_sha256=sha(legophys._native.__file__),robot_sha256=sha(robot),env=ee,source_camera_policy=source,started=now(),status='generating',actual_images=False,trainer_load_test=False,input_ready=False)
  if continuous:m.update(collection_intent=intent,mix_decision=mix)
  if place_row is not None:
   if selection is not None:
    m.update(selection_policy=selection_policy,selection_id=sid,selection_intent=str(selection/'intent.json'),selection_routes_sha256=sha(selection/'routes.json'));save(selection/'binding.json',dict(attempt_id=place_row.name,target=T,part=part,env=pre,route_sha256=m['selection_routes_sha256'],bound_before_acquisition=True))
   m.update(private_acquisition_for=place_row.name);pm=m|dict(attempt_id=place_row.name,command='place',stage='acquiring_hold',acquisition_manifest='acquisition/manifest.json');save(place_row/'manifest.json',pm)
  save(dest/'manifest.json',m);print(now(),place_row.name if place_row else aid,'started',flush=True)
  with (dest/'generation.log').open('x') as log:
   try:rc=subprocess.run([sys.executable,'-u',str(tools/'s1750_radial.py'),str(dest/'episode.npz')],cwd=tools,env=os.environ|ee,stdout=log,stderr=subprocess.STDOUT,timeout=1400).returncode;m.update(returncode=rc,status='recorded' if (dest/'episode.npz').exists() and rc==0 else 'no_recording')
   except subprocess.TimeoutExpired:m.update(status='probe_timeout')
  if m['status']=='recorded':
   with np.load(dest/'episode.npz') as z:m['result']=json.loads(str(z['result']));m['recording_sha256']=sha(dest/'episode.npz')
  m['generation_ended']=now();save(dest/'manifest.json',m);print(now(),aid,m['status'],flush=True)
  if place_row is not None:
   from place_acquire import finish_attempt
   finish_attempt(place_row,dest,m,pm);continue
  if not continuous and cmd=='grasp' and m.get('result',{}).get('grasp_pass') and time.time()<cut:
   from post import run as analysis
   from hold_support import audit
   motion=analysis('s1750_motion.py',[dest/'episode.npz'],dest,'grasp_prefix_check.log');j=json.loads((dest/'episode.motion.json').read_text()) if motion==0 else {}
   if j.get('from_hold_onset_through_last_observation',{}).get('jaw_frame_max_mm',100)<=2 and audit(dest,m)['passes'] and time.time()<cut:
    row=root/aid.replace('grasp','held-place')
    with (root/(row.name+'.log')).open('x') as log:subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(dest/'episode.npz'),str(row)],cwd=tools,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
if __name__=='__main__':
 while True:
  before=sum(1 for _ in root.glob('I*/manifest.json'));state=run()
  if not continuous:break
  if state=='waiting_for_balance':time.sleep(15);continue
  if sum(1 for _ in root.glob('I*/manifest.json'))==before:raise SystemExit('no fresh eligible seeds in assigned range; request next range, never reuse reserved families')
