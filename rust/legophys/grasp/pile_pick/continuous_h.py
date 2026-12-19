"""Forward-only list26r2 producer. Publish four-gate family reservations before stepping; H originals are never modified."""
import argparse,fcntl,hashlib,json,os,re,shutil,sys,time
from datetime import datetime,timezone
from pathlib import Path
import shard_c_collect as c
from shard_e_secure import qualified
A=c.ROOT/'batch_1950-1989/accepted.json'; HIST=c.D/'lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749/accepted.json'; V=c.D/'outputs/validation-next20-20261218/manifest.json'; DAY=c.OUT.parent
PIN='35bde24b0bbf43fdffe80ed4b4c476b8f70d3e159a11f580fa789efe9a102393';read=lambda f:json.loads(f.read_text());now=lambda:datetime.now(timezone.utc).isoformat();family=lambda seed:f'list26r2:seed_{seed:05d}'

def selected_entries():
 a=read(A);assert c.sha(A)==PIN and a['gates']==read(HIST)['gates'] and len(a['gates'])==4
 return a,{int(x['pile'].split('/')[0][5:]):x for x in a['accepted']}

def excluded():
 out=c.D/'outputs';used=set(read(V)['excluded_from_training_seeds']);used.update([1713,1730,1733,1736,1739]);evidence=[]
 for pat in ['overnight-20261218/*/*/manifest.json','day-20261218/*/*/manifest.json','dense-four-*/**/manifest.json','traj-smoke*/**/manifest.json']:
  for f in out.glob(pat):
   m=read(f);s=m.get('seed');match=re.fullmatch(r'(?:seed_)?0*(\d+)',str(s))
   if match:used.add(int(match[1]));evidence.append(str(f))
 for f in out.glob('traj-smoke*/*.jsonl'):
  for line in f.read_text().splitlines():
   m=json.loads(line);v=re.fullmatch(r'(?:seed_)?0*(\d+)',str(m.get('seed')))
   if v:used.add(int(v[1]))
  evidence.append(str(f))
 for f in out.glob('physics-stress-impact/settle/repro0618/s*/out/manifest.json'):
  # Conservative exclusion: source family was used in a separate recorded stress experiment.
  s=f.parents[1].name;match=re.fullmatch(r's(\d+)',s)
  if match:used.add(int(match[1]));evidence.append(str(f))
 for f in DAY.glob('*/block-*.json'):
  used.update(read(f)['seeds']);evidence.append(str(f))
 return used,evidence

def verify_pile(seed,x,native):
 p=A.parent/x['pile'];j=read(p/'pile.json');assert j['passed'] and j['engine']['native_sha256']==native;assert c.sha(p/'world.snapshot')==j['snapshot_sha256'];g=j['generation_recording'];assert c.sha(p/g['path'])==g['sha256'];cat=j['pile_eligible_list'];assert c.sha(cat['path'])==cat['sha256'];paths={}
 for k in ('gate-ejection.json','gate-hard-motion.json','gate-post-accept-30s-path30fps.json','gate-post-accept-30s-path30fps-cold.json'):
  f=p/k;z=read(f);paths[k]=c.sha(f)
  if 'hard-motion' in k:assert z['hard'] is False and x['hard_motion'] is False
  elif 'ejection' in k:assert z['ejected'] is False
  else:assert z['native_sha256']==native and z['rejected'] is False and z['rejected_path'] is False and z['rejected_rot'] is False and z['seconds']==30 and z['path_fps']==30 and z['window_s']==1 and z['max_net_mm']<=1 and z['max_window_path_mm']<=.5 and z['max_window_rot_rad']<=.05 and ('cold' not in k or z['cold_rebuild'] is True)
 for r in j['plan']:assert c.sha(p.parent/'pieces'/(r['part_id']+'.json'))==r['manifest_sha256']
 return dict(seed=seed,family=family(seed),pile=str(p),pile_sha256=c.sha(p/'pile.json'),snapshot_sha256=j['snapshot_sha256'],generation_recording_sha256=g['sha256'],catalog_sha256=cat['sha256'],gate_receipts=paths)

def reserve():
 a,entries=selected_entries();c.OUT.mkdir(exist_ok=True,parents=True)
 with (c.OUT/'.reservation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);used,evidence=excluded();seeds=sorted(entries.keys()-used)[:20];assert seeds and min(seeds)>=1950;number=len(list(c.OUT.glob('block-*.json')))+1;dest=c.OUT/f'block-{number:03d}.json';assert not dest.exists();native=a['post_accept_native_sha256'];families=[verify_pile(s,entries[s],native) for s in seeds];rec=dict(schema='continuous-H-reservation-v1',owner='H-continuous',created_utc=now(),source_pool=c.ROOT.name,accepted_file=str(A),accepted_sha256=c.sha(A),source_native=native,source_native_identity_sha256=c.sha(A.parent/'NATIVE.txt'),collector_native=c.ID['native_sha256'],wheel_sha256=c.ID['wheel_sha256'],source_change='New list26r2 accepted pool, distinct from sealed H list26. No claims on three-gate pools.',source_gates=a['gates'],frozen_validation_sha256=c.sha(V),campaign_exclusion_inputs=len(evidence),excluded_numeric_seeds=sorted(used),seeds=seeds,numeric_range=[seeds[0],seeds[-1]],families=families);c.save(dest,rec);print(dest,seeds,flush=True)

def run(block,start,limit):
 a,entries=selected_entries();desc=read(c.OUT/f'block-{block:03d}.json');assert c.sha(A)==desc['accepted_sha256'] and desc['owner']=='H-continuous' and c.sha(c.ROB)==c.ID['robot_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'] and c.sha(c.legophys._native.__file__)==c.ID['native_sha256'];n=0
 for j,s in enumerate(desc['seeds']):
  if s<start:continue
  if n>=limit or time.time()>=c.cutoff or shutil.disk_usage(c.OUT).free<45*2**30:return
  p=A.parent/entries[s]['pile'];cmd='push' if j%5==4 else 'grasp';name=f'H-c{block:03d}-{s}-{cmd}';d=c.OUT/name
  if d.exists():continue
  # No eligible pickup? Keep the family useful with a pre-action PUSH, never generate a VIEW.
  if cmd=='grasp' and not c.one(0,j,s,p,entries[s],PIN,cmd,'dryrun','upright',True):cmd='push';name=f'H-c{block:03d}-{s}-{cmd}';d=c.OUT/name
  if d.exists():continue
  c.one(0,j,s,p,entries[s],PIN,cmd,name,compact='upright' if cmd=='grasp' else True);m=read(d/'manifest.json');n+=int('recording' in m)
  if cmd=='grasp' and m.get('original_behavior_pass') and qualified(d)['physical_hold_check_pass'] and time.time()<c.cutoff:
   place=c.OUT/f'H-cheld{block:03d}-{s}-place';assert not place.exists();rc=c.calls(['shard_c_grasp_first.py',d,place],os.environ.copy(),d/'place_continuation.log',2700);n+=int((place/'episode.npz').is_file());print('PLACE',place,rc,flush=True)
  print('checkpoint',s,n,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='reserve':reserve()
 else:run(*map(int,sys.argv[2:5]))
