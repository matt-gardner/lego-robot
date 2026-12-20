"""Wait for the current batch without parallel physics; run prepared distinct resets."""
import fcntl,json,os,shutil,time
from pathlib import Path
os.environ.update(H_PLACE_ONLY='1',H_BATCH_DEADLINE=str(int(time.time()+7*86400)),LEGOPHYS_PROFILE='exact',LEGOPHYS_STICK_R1='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LP_NUM_THREADS='1')
import shard_c_collect as c
from shard_e_secure import qualified
read=lambda p: json.loads(p.read_text())
lock=(c.OUT/'producer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
for path,key in ((c.ROB,'robot_sha256'),(c.ID['wheel'],'wheel_sha256'),(c.legophys._native.__file__,'native_sha256')):assert c.sha(path)==c.ID[key]
for spec in read(c.OUT/('refill_extended.json' if os.environ.get('J_REFILL_SET')=='extended' else 'refill_candidates.json'))['plans']:
 s=spec['seed'];i=spec['target'];radius=spec['radius_m'];key=f'r{round(radius*1000):03d}-{s}-{i}';name='Jprep-place-'+key;row=c.OUT/name;place=c.OUT/('J-placeonly-'+key);v=read(c.OUT.parent.parent/'validation-next20-20261218/manifest.json');held={1720,1740,*v['excluded_from_training_seeds'],*(e['seed'] for e in v['entries'])}
 if s in held or row.exists():continue
 if shutil.disk_usage(c.OUT).free<45*2**30 or time.time()>=c.cutoff:raise SystemExit('reserve/deadline')
 pid=spec['prior_id'];assert Path(pid).name==pid and pid.startswith(('H-','J-placeonly-'));old=read((c.OUT if pid.startswith('J-') else c.OUT.parent/'H')/pid/'manifest.json');p=Path(old['pile']);a=p.parents[1]/'accepted.json';d=read(a);assert len(d['gates'])==4 and old['accepted_record'] in d['accepted'] and c.sha(a)==old['accepted_list_sha256'] and c.sha(p/'world.snapshot')==spec['snapshot_sha256'] and spec['historical_min_target_reset_delta_m']>=.005
 # Fail closed if any newer source has used this target and reset transform.
 duplicate=False;planned=spec['preflight']
 for f in [*(c.OUT.parent.parent/'overnight-20261218').glob('*/*/manifest.json'),*c.OUT.parent.glob('*/*/manifest.json')]:
  m=read(f);tr=m.get('rigid_transform');
  if m.get('seed')!=s or m.get('target_index')!=i or not tr:continue
  if abs(float(tr['OFFX'])-planned['off'][0])+abs(float(tr['OFFY'])-planned['off'][1])<.0001 and abs(float(tr['PILE_YAW_DEG'])-planned['yaw_deg'])<.01:duplicate=True;break
 if duplicate:continue
 os.environ.update(J_REFILL_TARGET=str(i),J_REFILL_RADIUS=str(radius),J_REFILL_PREFLIGHT=json.dumps(planned));c.one(0,0,s,p,old['accepted_record'],c.sha(a),'grasp',name,'upright');m=read(row/'manifest.json');c.save(row/'reset_provenance.json',spec)
 if m.get('original_behavior_pass') and qualified(row)['physical_hold_check_pass']:
  rc=c.calls(['shard_c_grasp_first.py',row,place],os.environ.copy(),row/'place_continuation.log',2700);print('PLACE',place.name,rc,flush=True)
 print('FINISHED',name,m['status'],flush=True)
