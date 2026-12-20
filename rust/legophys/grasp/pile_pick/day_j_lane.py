"""One exclusive J producer, reading only historical H training piles; restart-safe new rows."""
import fcntl,json,os,shutil,time
from pathlib import Path
os.environ.update(H_PLACE_ONLY='1',H_PREFER_FRESH_PAIR='1',H_BATCH_DEADLINE=str(int(time.time()+7*86400)),LEGOPHYS_PROFILE='exact',LEGOPHYS_STICK_R1='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LP_NUM_THREADS='1')
import shard_c_collect as c
from shard_e_secure import qualified
read=lambda p: json.loads(p.read_text())
c.OUT.mkdir(exist_ok=True,parents=True)
lock=(c.OUT/'producer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for path,key in ((c.ROB,'robot_sha256'),(c.ID['wheel'],'wheel_sha256'),(c.legophys._native.__file__,'native_sha256')): assert c.sha(path)==c.ID[key]
out=c.D/'outputs'; root=c.D/'lego-canonical/piles-rust-v13-0616-list26'
prior=list((out/'day-20261218/H').glob('H-*/manifest.json')); seeds=set()
for p in prior:
 m=read(p); seeds.add(m['seed'])
for p in [*prior,*(out/'overnight-20261218').glob('*/*/manifest.json'),*c.OUT.glob('*/manifest.json')]:
 m=read(p);i=m.get('target_index');s=m.get('seed');
 if i is not None:
  for cmd in ('grasp','place'): c.EXCLUDED.add((s,i,cmd))
queue=[]
for f in sorted(root.glob('batch_*/accepted.json')):
 if f.parent.name not in ('batch_1710-1749','batch_1750-1789','batch_1790-1829'):continue
 a=read(f);assert len(a['gates'])==4;h=c.sha(f)
 for e in a['accepted']:
  pile=f.parent/e['pile'];s=int(pile.parent.name.split('_')[1]);
  if s in seeds:queue.append((s,pile,e,h))
queue.sort(key=lambda t:(t[0]!=1784, abs(t[0]-1784)))
for rotation in range(1000):
 useful=False
 for s,pile,e,h in queue:
  if time.time()>=c.cutoff or shutil.disk_usage(c.OUT).free<45*2**30:raise SystemExit('deadline/disk reserve')
  v=read(out/'validation-next20-20261218/manifest.json');held={1720,1740,*v['excluded_from_training_seeds'],*(entry.get('seed') for entry in v['entries'])}
  if s in held:continue
  key=f'{rotation:03}-{s}'; name='Jprep-place-'+key;row=c.OUT/name;place=c.OUT/('J-placeonly-'+key)
  if row.exists():continue
  c.one(0,0,s,pile,e,h,'grasp',name,'upright');m=read(row/'manifest.json');i=m.get('target_index');
  if i is None:continue
  useful=True;c.EXCLUDED.add((s,i,'grasp'));c.EXCLUDED.add((s,i,'place'))
  if m.get('original_behavior_pass') and qualified(row)['physical_hold_check_pass']:
   rc=c.calls(['shard_c_grasp_first.py',row,place],os.environ.copy(),row/'place_continuation.log',2700); print('PLACE',place.name,rc,flush=True)
  print('FINISHED',name,m['status'],flush=True)
 if not useful and not any((c.OUT/('Jprep-place-%03d-%d'%(rotation,s))/'episode.npz').exists() for s,*_ in queue): break
