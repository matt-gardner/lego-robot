"""Read-only pre-action target queue inspection. Never create output or run dynamics."""
import sys,json
import shard_c_collect as c
start,end=map(int,sys.argv[1:3]);cmd=sys.argv[3] if len(sys.argv)>3 else 'grasp';assert cmd in ('grasp','push','view') and 1710<=start<=end<=1829
for f in [*(c.D/'outputs/overnight-20261218').glob('*/*/manifest.json'),*c.OUT.glob('H-*/manifest.json')]:
 m=json.loads(f.read_text());c.EXCLUDED.add((m.get('seed'),m.get('target_index'),m.get('command')))
for batch in ('batch_1710-1749','batch_1750-1789','batch_1790-1829'):
 f=c.ROOT/batch/'accepted.json';a=json.loads(f.read_text());assert len(a['gates'])==4
 for entry in a['accepted']:
  pile=f.parent/entry['pile'];seed=int(pile.parent.name[5:]);
  if not start<=seed<=end:continue
  rows=c.one(0,0,seed,pile,entry,c.sha(f),cmd,'dryrun','upright' if cmd=='grasp' else True,True);plan=json.loads((pile/'pile.json').read_text())['plan'];print(seed,len(plan),[(plan[i]['part_id'],i,over,near) for _,i,over,near in rows[:3]],flush=True)
