"""Bounded one-lane daytime producer. Skip previously targeted identities, preserve misses."""
import json, os, shutil, sys, time
from pathlib import Path
import shard_c_collect as c
from shard_e_secure import qualified
assert c.sha(c.ROB)==c.ID['robot_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'] and c.sha(c.legophys._native.__file__)==c.ID['native_sha256']
c.OUT.mkdir(exist_ok=True,parents=True)
old=c.D/'outputs/overnight-20261218'
for f in [*old.glob('*/*/manifest.json'),*c.OUT.glob('H-*/manifest.json')]:
 m=json.loads(f.read_text());c.EXCLUDED.add((m.get('seed'),m.get('target_index'),m.get('command')))
start,limit,offset=map(int,sys.argv[1:]);assert 1710<=start<=1829 and 0<limit<=8
n=0;mid=0
for batch in ('batch_1710-1749','batch_1750-1789','batch_1790-1829'):
 f=c.ROOT/batch/'accepted.json';a=json.loads(f.read_text());assert len(a['gates'])==4
 for entry in a['accepted']:
  pile=f.parent/entry['pile'];seed=int(pile.parent.name[5:]);assert 1710<=seed<=1829
  if seed<start:continue
  if n>=limit or time.time()>=c.cutoff or shutil.disk_usage(c.OUT).free<45*2**30:sys.exit(0)
  # Central VIEW/GRASP quotas can close while distinct PLACE evidence is still needed.
  # In this mode a new pickup is a potential prefix, never an additional PLACE.
  cmd='grasp' if os.environ.get('H_PLACE_FIRST')=='1' else ('grasp','grasp','view','grasp','push')[(mid+offset)%5];mid+=1
  name=f'H-{offset:03}-{seed}-{cmd}';row=c.OUT/name
  if row.exists():continue
  c.one(0,mid,seed,pile,entry,c.sha(f),cmd,name,compact='upright' if cmd=='grasp' else True)
  m=json.loads((row/'manifest.json').read_text());n+=int('recording' in m)
  if cmd=='grasp' and m.get('original_behavior_pass') and qualified(row)['physical_hold_check_pass'] and (seed,m['target_index'],'place') not in c.EXCLUDED and time.time()<c.cutoff:
   place=c.OUT/f'H-held{offset:03}-{seed}-place';rc=c.calls(['shard_c_grasp_first.py',row,place],os.environ.copy(),row/'place_continuation.log',2700);n+=int((place/'episode.npz').is_file());print('PLACE',place,rc,flush=True)
  print('checkpoint',seed,n,flush=True)
