"""One generation lane. Append-only attempts; all seeds must be four-gate accepted."""
import os,sys,time,json,hashlib,subprocess,datetime,traceback
from pathlib import Path
repo=Path(__file__).resolve().parents[2]; tools=repo/'rust/legophys/grasp/pile_pick'; sys.path.insert(0,str(tools))
base=Path('/mnt/dockyard/lego-robot-data'); root=base/'outputs/overnight-20261218/D'; piles=base/'lego-canonical/piles-rust-v13-0616-list26'
wheel=next(Path('/mnt/dockyard/lego-robot/outputs/exact-release-ec70a6fd/wheels').glob('*.whl'));robot=base/'outputs/dense-pick/scan/robot-6d84c235.json';
env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LP_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LEGOPHYS_PROFILE='exact',LEGOPHYS_STICK_R1='1',ARM_DT='0.002',JAW_BAND_RULE='swept',OPEN_FRAC='0.3',ROBOT_FILE=str(robot));os.environ.update(env)
import numpy as np,legophys
from push_try import load,is_top
from pile_pick import world_points,shape_points
sha=lambda p: hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def save(p,o):
 tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def generate():
 assert sha(wheel)=='284581ad2ada2ae0dd1a5f3cc214784ffa54827513f9a55622160073c0b92644' and sha(legophys._native.__file__)=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042' and sha(robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176' and 'profile=exact' in legophys.CONFIG
 rows=[]
 for b in ('batch_1870-1909','batch_1910-1949'):
  a=piles/b/'accepted.json';j=json.loads(a.read_text());assert len(j['gates'])==4;rows.extend((a,rec) for rec in j['accepted'])
 sequence=('push','view','place','grasp','place','push','grasp','view');i=0
 while time.time()<datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp():
  a,rec=rows[i%len(rows)];pile=a.parent/rec['pile'];seed=int(pile.parent.name.split('_')[1]);round_=i//len(rows);cmd=sequence[(i+round_*3)%len(sequence)];idx=i;i+=1
  aid=f'D{idx:05d}-s{seed}-{cmd}';dest=root/aid
  if dest.exists():continue
  mode=os.environ.get('D_NARROW_PILOT','');pilot=mode in ('1','upright');pilot_seeds=(1934,1935,1937) if mode=='upright' else (1911,1918,1925)
  if pilot and (round_ or seed>max(pilot_seeds)):return
  if pilot and seed not in pilot_seeds:continue
  pj,P,txt=load(pile);wp=world_points(P,[shape_points(t) for t in txt]);choices=[];used={}
  for f in root.glob('D*/manifest.json'):
   m=json.loads(f.read_text());used[m['part']]=used.get(m['part'],0)+1
  for k,w in enumerate(wp):
   if not is_top(wp,k):continue
   lo,hi=w.min(0),w.max(0);span=hi-lo;h=span[2];sz=max(span[:2]);part=pj['plan'][k]['part_id'];clutter=int((np.linalg.norm(P[:,:2]-P[k,:2],axis=1)<.035).sum());r=np.linalg.norm(P[k,:2]-P[:,:2].mean(0));upright=abs(1-2*(P[k,4]**2+P[k,5]**2));
   if cmd=='view':score=min(sz,.06)*75+h*18+clutter*.2
   elif cmd=='push':score=-abs(sz-.022)*180-abs(h-.012)*220-abs(lo[2]-.001)*110+min(clutter,3)*.10
   else:score=(part.startswith(('3004','3005','3003','3010','3622')))*2-abs(h-.012)*100-abs(sz-.025)*45+upright*1.6+min(clutter,4)*.12+r*5
   if pilot:
    # True planar footprint width/length from local geometry projected onto its horizontal principal axes.
    _,axes=np.linalg.eigh(np.cov(w[:,:2].T));short,long=np.sort(np.ptp(w[:,:2]@axes,axis=0));score=4*part.startswith(('3004','3010','3622','3005'))-abs(short-.008)*420-abs(long-.024)*95-abs(h-.012)*220-min(abs(lo[2]+.003),.04)*60-abs(clutter-2)*.4+r*3
    if mode=='upright':
     # Prefer a real exposed vertical sidewall of a named brick (not a shallow slope).
     from pile_pick import quat_rot
     face_up=np.max(np.abs(quat_rot(P[k,3:])[2,:]));brick=part.startswith(('3005','3004','3010','3622'));score=14*brick+4*face_up-abs(h-.0118)*360-min(abs(lo[2]+.003),.04)*72-abs(clutter-3)*.33-abs(short-.010)*75
   choices.append((score-used.get(part,0)*2.,k))
  T=sorted(choices,reverse=True)[min(round_%4,len(choices)-1)][1];part=pj['plan'][T]['part_id'];ee=dict(env,PILE=str(pile),TARGET=str(T),CMD=cmd,R_TARGET=str((.20,.215,.235,.225)[('push','view','place','grasp').index(cmd)]),GOAL_DIST=str((.075,.09,.11)[idx%3]));
  if cmd=='push':ee.update(DIR_DEG=str((90,-90,105,-75,80,-105)[(idx//3)%6]),DIST_MM=str((25,27,30,32)[idx%4]),TIP_BELOW_MM='7')
  if cmd=='grasp':ee['GRASP_ONLY']='1'
  try:dest.mkdir()
  except FileExistsError:continue
  m=dict(attempt_id=aid,command=cmd,seed=seed,split=pj.get('split'),split_group=f'list26:seed_{seed}',part=part,target=T,pile=str(pile),source_base='09f66db',accepted_list=str(a),accepted_sha256=sha(a),accepted_record=rec,pile_sha256=sha(pile/'pile.json'),snapshot_sha256=sha(pile/'world.snapshot'),wheel_sha256=sha(wheel),native_sha256=sha(legophys._native.__file__),robot_sha256=sha(robot),env=ee,started=now(),status='generating',actual_images=False,trainer_load_test=False,input_ready=False);save(dest/'manifest.json',m)
  try:
   with (dest/'generation.log').open('x') as log:
    proc=subprocess.run([sys.executable,'-u',str(tools/'s1750_radial.py'),str(dest/'episode.npz')],cwd=tools,env=os.environ|ee,stdout=log,stderr=subprocess.STDOUT,timeout=1100)
   m.update(returncode=proc.returncode,status='recorded' if (dest/'episode.npz').exists() else 'no_recording')
  except subprocess.TimeoutExpired:m.update(status='probe_timeout')
  if (dest/'episode.npz').exists():
   with np.load(dest/'episode.npz') as d:m['result']=json.loads(str(d['result']));m['recording_sha256']=sha(dest/'episode.npz')
  m['generation_ended']=now();save(dest/'manifest.json',m);print(aid,m['status'],flush=True)
if __name__=='__main__':generate()
