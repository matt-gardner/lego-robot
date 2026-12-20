"""Bounded cold-start shard C collection. No simulation source modifications."""
import collections,datetime,hashlib,json,math,os,sys,subprocess,time,traceback
from pathlib import Path
import numpy as np
import legophys
import pile_pick as p
from push_try import load
D=Path('/mnt/dockyard/lego-robot-data'); OUT=D/'outputs/day-20261218/J'; ROOT=D/'lego-canonical/piles-rust-v13-0618-list26r2'; HERE=Path(__file__).resolve().parent
ID=json.loads((D/'outputs/dense-four-s1750/identity.json').read_text()); ROB=Path(ID['robot']); cutoff=float(os.environ.get('H_BATCH_DEADLINE','0'))
def sha(f): return hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()
def save(f,v):
 tmp=f.with_suffix(f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n'); tmp.replace(f)
def calls(args,env,log,timeout):
 with log.open('x') as out:
  try: return subprocess.run([sys.executable,'-u',*map(str,args)],cwd=HERE,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=timeout).returncode
  except subprocess.TimeoutExpired: return 124
def jobs():
 seeds=[]
 for batch in ['batch_1790-1829','batch_1830-1869']:
  f=ROOT/batch/'accepted.json'; a=json.loads(f.read_text()); assert len(a['gates'])==4
  for entry in a['accepted']:
   pile=ROOT/batch/entry['pile']; seed=int(pile.parent.name.split('_')[1]); assert 1790<=seed<=1869
   if seed==1860:continue # historical regression pile
   seeds.append((seed,pile,entry,sha(f)))
 for epoch in range(1000):
  for j,(seed,pile,entry,h) in enumerate(seeds):
   cmd=['view','push','place','grasp','push','place'][(j+epoch)%6]; name=f'C-{epoch:03d}-{seed}-{cmd}'; yield epoch,j,seed,pile,entry,h,cmd,name

EXCLUDED=set()
def one(epoch,j,seed,pile,entry,h,cmd,name,compact=False,rank_only=False):
 source_pool=pile.parents[2].name; assert source_pool=='piles-rust-v13-0616-list26'; namespace='list26'
 row=OUT/name
 if row.exists():return
 pj,P,texts=load(pile); wp=p.world_points(P,[p.shape_points(x) for x in texts]); lo=np.array([v.min(0) for v in wp]); hi=np.array([v.max(0) for v in wp]); ctr=(lo+hi)/2; radius=np.linalg.norm(ctr[:,:2]-ctr[:,:2].mean(0),axis=1); radial=radius.argsort().argsort()/(len(P)-1)
 rows=[]
 for i in range(len(P)):
  overlap=np.all(np.minimum(hi[:,:2],hi[i,:2]+.003)>np.maximum(lo[:,:2],lo[i,:2]-.003),axis=1); overlap[i]=False; over=int((overlap & (hi[:,2]>hi[i,2]-.002)).sum()); near=int((np.linalg.norm(ctr[:,:2]-ctr[i,:2],axis=1)<.035).sum()-1)
  ext=hi[i]-lo[i]; z=float(np.max(abs(p.quat_rot(P[i,3:])[2,:]))); desired=[.87,.52,.73,.35][(j//3+epoch)%4]; desiredcover=int((epoch+j)%7==6)
  score=1.6*abs(over-desiredcover)+2*abs(radial[i]-desired)+max(0,(ext[2]-.032)*100)+max(0,(.006-ext[2])*180)+(1-z)*9
  if cmd in ('place','grasp'):score+=max(0,(max(ext[:2])-.035)*85)+max(0,(.009-ext[2])*720)
  if cmd=='push': score+=5*max(0,lo[i,2]-.005)+max(0,(.008-ext[2])*300)
  if cmd=='view':score-=min(.04,max(ext[:2]))*20
  if compact:
   # Tightest observed hull-aligned rectangle; axis-aligned footprint can make a narrow rotated brick look square.
   from scipy.spatial import ConvexHull
   pts=wp[i][:,:2];hull=pts[ConvexHull(pts).vertices];edges=np.diff(np.r_[hull,hull[:1]],axis=0);angles=np.arctan2(edges[:,1],edges[:,0]);cs,sn=np.cos(angles),np.sin(angles);span=np.ptp(pts@np.vstack([cs,sn]),axis=0);cross=np.ptp(pts@np.vstack([-sn,cs]),axis=0);ii=np.argmin(span*cross);short,long=sorted([span[ii]*1000,cross[ii]*1000]);hmm=ext[2]*1000
   score=abs(short-8.5)*.8+abs(long-24)*.16+abs(hmm-12)*.55+over*10+abs(near-2)*.7+max(0.,lo[i,2]-.01)*450+12*(1-z)+max(.4-radial[i],0.)*4
   if cmd=='push':
    score=abs(hmm-9)*.3+max(0.,lo[i,2]-.002)*900+over*7+abs(short-14)*.24+abs(long-29)*.14+abs(near-2)*.6
    # Prefer a reachable lateral face for the unmodified closed-jaw stroke.
    # Penalize (do not exclude) extremely low, long, or tall targets. Keep the
    # established scan's 5 mm face / 40 mm footprint guidance prospective only.
    score+=max(0.,6-hmm)*4+max(0.,long-40)*.7+max(0.,hmm-18)*.9
    if not (D/'lego-canonical/pieces/source/ldraw/parts'/(pj['plan'][i]['part_id']+'.dat')).is_file():score+=10
   if cmd=='view':
    # Previous compact GRASP-derived chooser favored targets too small for the unchanged wrist gate.
    # Prefer broad exposed pre-action silhouettes on real CAD. Rank only; no pixel qualification here.
    projected_hull_area_mm2=ConvexHull(pts).volume*1e6
    score=abs(min(900,projected_hull_area_mm2)-750)*.008+max(0.,18-short)*.5+max(0.,long-55)*.12+over*5+near*.16
    if not (D/'lego-canonical/pieces/source/ldraw/parts'/(pj['plan'][i]['part_id']+'.dat')).is_file():continue
   if compact=='upright':
    import re
    pid=pj['plan'][i]['part_id'];desc=json.loads(texts[i]).get('provenance',{}).get('description','');basic=bool(re.match(r'^(300[1-9]|3010|3622|3065)(?:\D|$)',pid));score+=60*(not basic)+max(0.,1-z)*1300+abs(hmm-11.2)*.9+over*20
    # New rotations: admit compact parallel-sided brick variants with real CAD.
    # The first two forced nonduplicate basics had 8/5 overhead AABB hits and 8/18
    # neighbors; each missed. Reject crowded candidates *before* any physical tick.
    rect=bool(re.match(r'^Brick\s+[12]\s*x\s*[1-4](?:\s|$)',desc,re.I))
    cad=(D/'lego-canonical/pieces/source/ldraw/parts'/(pid+'.dat')).is_file()
    if not ((basic or rect) and z>=.99 and cad and 6.5<=short<=19 and long<=36 and 7<=hmm<=14 and over<=3 and near<=9):continue
    if rect and not basic:score-=60
    score+=near*1.1 + max(0.,.65-radial[i])*6

  if (seed,i,cmd) in EXCLUDED:continue
  rows.append((score,i,over,near))
 if cmd=='grasp' and os.environ.get('H_PREFER_FRESH_PAIR')=='1':
  # Prefer targets eligible for both a new pickup and a nonduplicate continuation.
  # Fall back to the original fresh-pickup ranking if no new pair exists.
  rows=[r for r in rows if (seed,r[1],'place') not in EXCLUDED] or rows
 if rank_only:return sorted(rows)
 if name.startswith('Jprep-place-') and rows:
  from h_pick_clearance import select_base
  tried=[];pile_centre=np.vstack(wp)[:,:2].mean(0)
  radius=float(os.environ['J_REFILL_RADIUS']) if name.startswith('Jprep-place-r') else .215
  if name.startswith('Jprep-place-r'):
   assert radius in (.195,.20,.205,.21,.22,.225,.23,.235,.245); rows=[r for r in rows if r[1]==int(os.environ['J_REFILL_TARGET'])]
  for candidate in sorted(rows)[:3]:
   t=candidate[1];a=(wp[t].max(0)+wp[t].min(0))[:2]/2;v=a-pile_centre
   pre=select_base(P,texts,t,a,math.pi-math.atan2(v[1],v[0]),radius,ROB,.3);tried.append(dict(target=t,radius_m=radius,**pre))
   if pre['found']:
    if name.startswith('Jprep-place-r'):
     expected=json.loads(os.environ['J_REFILL_PREFLIGHT']);assert pre['off']==expected['off'] and pre['yaw_deg']==expected['yaw_deg']
    rows=[candidate];break
  else:
   row.mkdir();save(row/'pickup_path_preflight.json',dict(candidates=tried));save(row/'manifest.json',dict(id=name,seed=seed,split_group=f'{namespace}:seed_{seed:05d}',source_pool=source_pool,accepted_list_sha256=h,command='grasp',requested_command='place',stage='private_acquisition',quota_credit=False,standalone=False,target_index=None,target_part=None,status='preflight_no_route',physics_ticks=0));return
 if not rows:
  row.mkdir();save(row/'manifest.json',dict(id=name,seed=seed,command=cmd,split=None,split_group=f'{namespace}:seed_{seed:05d}',source_pool=source_pool,target_part=None,target_index=None,pile=str(pile),accepted_record=entry,accepted_list_sha256=h,status='generation_failed',plan_rc=0,preflight_refusal='no_upright_parallel_sided_brick',physics_ticks=0));return
 rows.sort(); k=min(epoch//2%4,len(rows)-1); _,i,over,near=rows[k]; row.mkdir(); target=pj['plan'][i]['part_id']; envbase=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LP_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LEGOPHYS_PROFILE='exact',LEGOPHYS_STICK_R1='1',ARM_DT='0.002',JAW_BAND_RULE='swept',OPEN_FRAC='0.3',ROBOT_FILE=str(ROB),PILE=str(pile),TARGET=str(i),CMD=cmd,R_TARGET=str((.215,.235,.205)[(j+epoch)%3] if cmd!='view' else (.215,.20,.235)[epoch%3]),GOAL_DIST=str((.075,.09,.11)[(j+epoch)%3]))
 if cmd=='push':envbase.update(DIST_MM=str((22,27,32)[(j+epoch)%3]),DIR_DEG=str((90,135,-90,-135)[(j+epoch)%4]),TIP_BELOW_MM='7')
 if compact:
  envbase.update(R_TARGET='.235' if cmd!='push' else '.200',GOAL_DIST='.11');
  if cmd=='push':envbase.update(DIST_MM='25',DIR_DEG='90',PUSH_CORRECT='0')
 if cmd=='grasp':envbase.update(GRASP_ONLY='1',H_SHORT_HELD_REST='1')
 m=dict(id=name,split=None,split_group=f'{namespace}:seed_{seed:05d}',source_pool=source_pool,seed=seed,command=cmd,target_index=i,target_part=target,coverage=dict(overlaps_above_aabb=over,neighbors_35mm=near,radial_percentile=float(radial[i]),extents_mm=((hi[i]-lo[i])*1000).tolist(),pile_count=len(P)),pile=str(pile),accepted_record=entry,accepted_list_sha256=h,pile_sha256=sha(pile/'pile.json'),snapshot_sha256=sha(pile/'world.snapshot'),robot_sha256=ID['robot_sha256'],wheel_sha256=ID['wheel_sha256'],native_sha256=ID['native_sha256'],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),env=envbase,driver='s1750_radial.py',status='generating',actual_images=False,trainer_load_tested=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 if name.startswith('Jprep-place-'):
  assert pre['found'] and tried[-1]['target']==i;save(row/'pickup_path_preflight.json',dict(candidates=tried));assert cmd=='grasp' and os.environ.get('H_PLACE_ONLY')=='1';m.update(requested_command='place',stage='private_acquisition',quota_credit=False,standalone=False,intended_place_id=name.replace('Jprep-place-','J-placeonly-'))
 save(row/'manifest.json',m); print(name,target,i,flush=True); rc=calls(['s1750_radial.py',row/'episode.npz'],dict(os.environ,**envbase),row/'generation.log',1850 if compact else 1100); finish_original(row,m,cmd,rc)

def finish_original(row,m,cmd,rc):
 m['generation_rc']=rc; m['status']='generation_failed';
 if rc==0 and (row/'episode.npz').exists():
  with np.load(row/'episode.npz') as d:r=json.loads(str(d['result'])); m.update(recording='episode.npz',recording_sha256=sha(row/'episode.npz'),original_behavior_pass=bool(r.get('pass') if cmd in ('push','view') else r.get('grasp_pass') if cmd=='grasp' else r.get('picked') and r.get('placed') and not r.get('aborted')),frames=len(d['t']),controls=len(d['cmd']),goal_xy=r['env']['GOAL'],rigid_transform={k:r['env'][k] for k in ('OFFX','OFFY','PILE_YAW_DEG')},status='recorded')
 save(row/'manifest.json',m)
if __name__=='__main__':
 assert sha(legophys._native.__file__)==ID['native_sha256'] and sha(ROB)==ID['robot_sha256'] and sha(ID['wheel'])==ID['wheel_sha256']; lane=int(sys.argv[1]); lanes=int(sys.argv[2]);
 for n,job in enumerate(jobs()):
  if time.time()>=cutoff:break
  if n%lanes!=lane:continue
  try:one(*job)
  except Exception:traceback.print_exc();time.sleep(3)
