"""Two fresh D worlds, predeclared off-center contact on elongated parts. Reuse 909d11e hull-sweep preflight; no solver edits."""
from collect import *
import math
from scipy.spatial import cKDTree
import pick_plan
TROOT=Path(os.environ.get('D_STROKE_CHECKOUT','/tmp/shard-d-stroke'));TT=TROOT/'rust/legophys/grasp/pile_pick';assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=TROOT,text=True).strip()=='909d11eacc9ff83ba252b3234059ff64527441a7'
def choose(P,texts):
 ww=world_points(P,[pick_plan.dense_points(t,spacing=.002) for t in texts]);allp=np.vstack(ww);owner=np.repeat(np.arange(len(ww)),[len(w) for w in ww]);cen=allp[:,:2].mean(0);cands=[]
 for T,w in enumerate(ww):
  lo,hi=w.min(0),w.max(0);c=(lo+hi)/2;axes=np.linalg.eigh(np.cov(w[:,:2].T))[1];short,long=np.sort(np.ptp(w[:,:2]@axes,axis=0));
  if not (.028<=long<=.11 and short<long*.7 and .002<hi[2]-lo[2]<.04):continue
  oth=allp[(owner!=T)&(allp[:,2]>lo[2]+.001)];
  if not len(oth):continue
  tree=cKDTree(oth[:,:2]);s=w[::max(1,len(w)//120),:2]
  base=math.degrees(math.atan2(axes[1,0],axes[0,0]));near=int((np.linalg.norm(P[:,:2]-c[:2],axis=1)<.045).sum())-1
  for add in (-25,0,25,155,180,205):
   angle=base+add;th=math.radians(angle);u=np.array([math.cos(th),math.sin(th)]);lat=np.array([-u[1],u[0]]);p=(w[:,:2]-c[:2])@u;q=(w[:,:2]-c[:2])@lat
   for off in (.58*q.min(),.58*q.max()):
    if abs(off)<.005:continue
    mask=abs(q-off)<.0045
    if not mask.any():continue
    low=p[mask].min();z=w[mask&(p<low+.004),2];
    if np.ptp(z)<.0025:continue
    contact=c[:2]+off*lat+low*u;dist=float(tree.query(np.linspace(contact-u*.020,contact+u*.020,20))[0].min());clear=float(tree.query(np.concatenate([s+u*x for x in (0,.008,.016)]))[0].min())
    score=min(dist,.024)+.4*min(clear,.018)+.00025*min(near,6)-.12*abs(z.min()+.003)
    cands.append((score,T,angle,off,dist,clear,long,short,near))
 if not cands:raise RuntimeError('No elongated off-center patch candidates')
 return max(cands)
def one(idx,seed,goal,stroke):
 b=piles/'batch_1910-1949';a=b/'accepted.json';al=json.loads(a.read_text());assert len(al['gates'])==4;rec=next(r for r in al['accepted'] if r['pile'].split('/')[0]==f'seed_{seed:05d}');d=b/rec['pile'];pj,P,tx=load(d);s,T,ang,offset,dist,clear,long,short,near=choose(P,tx);aid=f'D{idx:05d}-s{seed}-push';row=root/aid
 if row.exists():return
 row.mkdir();ee=dict(env,PILE=str(d),TARGET=str(T),CMD='push',PILE_DIR_DEG=repr(ang),LOCAL_OFF_MM=repr(float(offset*1000)),RAD_M='.225',GOAL_SHIFT_MM=str(goal),STROKE_MM=str(stroke),PUSH_CORRECT='0');m=dict(attempt_id=aid,command='push',seed=seed,split=pj.get('split'),split_group=f'list26:seed_{seed}',part=pj['plan'][T]['part_id'],target=T,pile=str(d),source_base='909d11eacc9ff83ba252b3234059ff64527441a7',driver='s1750_clean_push.py plan then dense_run.py with frozen plan',accepted_list=str(a),accepted_sha256=sha(a),accepted_record=rec,pile_sha256=sha(d/'pile.json'),snapshot_sha256=sha(d/'world.snapshot'),wheel_sha256=sha(wheel),native_sha256=sha(legophys._native.__file__),robot_sha256=sha(robot),env=ee,selection=dict(projected_extents_mm=[short*1000,long*1000],sampled_stroke_clearance_mm=dist*1000,sampled_translated_part_clearance_mm=clear*1000,nearby_centers=near),started=now(),status='generating',actual_images=False,trainer_load_test=False,input_ready=False);save(row/'manifest.json',m)
 with (row/'generation.log').open('x') as log:
  def call(file,args,timeout):return subprocess.run([sys.executable,'-u',str(TT/file),*map(str,args)],env=os.environ|ee,cwd=TT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
  try:
   m['plan_rc']=call('s1750_clean_push.py',[row],110);assert m['plan_rc']==0,'one selected geometry failed full hull/IK preflight';pl=row/'plan.json';plan=json.loads(pl.read_text());ee.update(plan['placement'],GOAL=','.join(repr(float(x)) for x in plan['goal_xy_m']),PUSH_LOCAL_PLAN=str(pl));m['plan_sha256']=sha(pl);save(row/'manifest.json',m);rc=call('dense_run.py',[row/'episode.npz'],1100);m.update(returncode=rc,status='recorded' if rc==0 and (row/'episode.npz').exists() else 'no_recording')
   if m['status']=='recorded':
    with np.load(row/'episode.npz') as z:m['result']=json.loads(str(z['result']));m['recording_sha256']=sha(row/'episode.npz')
    m['independent_goal_audit_rc']=call('s1750_goal_audit.py',[row/'episode.npz'],90)
  except subprocess.TimeoutExpired:m.update(status='probe_timeout')
  except Exception:m.update(status='no_recording',error=traceback.format_exc())
 m['generation_ended']=now();save(row/'manifest.json',m);print(aid,m['status'],flush=True)
if __name__=='__main__':
 assert sha(wheel)=='284581ad2ada2ae0dd1a5f3cc214784ffa54827513f9a55622160073c0b92644' and sha(legophys._native.__file__)=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042' and sha(robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176';
 for trial in ((40,1913,16,24),(53,1927,20,29)):
  if time.time()>=datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp():break
  one(*trial)
