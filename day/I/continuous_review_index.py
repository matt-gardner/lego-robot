"""Private continuous-run index. Keep energy-flagged sources review-only; never touch holdouts or call a trainer/renderer."""
from grounded_index import inspect
from collect import root,history_root,base,continuous,sha,now,save
import json,sys
from pathlib import Path

def run(name):
 assert continuous and name.replace('-','').isalnum();loc=root/'checkpoints'/(name+'.json');assert not loc.exists();read=lambda p:json.loads(p.read_bytes());cf=base/'outputs/validation-next20-20261218/manifest.json';lf=history_root/'validation-intake/family-exclusions.json';c=read(cf);local=read(lf);assert c['complete'] and len(c['entries'])==20
 excluded=set(c['excluded_from_training_seeds']);blocked=set(local['families']);frozen_hashes={e['recording_sha256'] for e in c['entries']}|{e['prefix_sha256'] for e in c['entries'] if e.get('prefix_sha256')};progress=read(root/'progress.json');rows=[]
 for r in progress['attempt_manifests']:
  assert r['seed'] not in excluded and r['canonical_pile_group'] not in blocked
  if not r['grounded_behavior_success']:continue
  d=root/r['id'];m=read(d/'manifest.json');assert not r['id'].startswith('Icontrolled-') and m['recording_sha256'] not in frozen_hashes and m.get('prefix_sha256') not in frozen_hashes
  if m.get('prefix_source'):
   assert Path(m['prefix_source']).resolve().is_relative_to(root.resolve()) and sha(Path(m['prefix_source']))==m['prefix_sha256']
  row=inspect(r);row['recording_kind']='paired_variant' if d.name.startswith('Iab') else 'ordinary';row['original_energy_gate_passed']=r['original_physics_clear'];row['training_admitted']=False;row['prefix_sha256']=m.get('prefix_sha256');rows.append(row)
 assert len({r['sha256']['episode.npz'] for r in rows})==len(rows)
 if name.startswith('review-first-') and name.endswith('-grounded'):
  assert int(name[len('review-first-'):-len('-grounded')])==len(rows),'count changed; retry with the actual cohort size before publishing'
 save(loc,dict(created=now(),source_status=progress['updated'],scope='continuous-001 confirmed image-grounded recordings including identified paired variants; controlled experiments excluded; no training admission or energy waivers',central_holdout_manifest_sha256=sha(cf),local_family_exclusions_sha256=sha(lf),rows=rows));print(loc,sha(loc),len(rows),'verified rows;',sum(r['original_energy_gate_passed'] for r in rows),'original energy clear')
if __name__=='__main__':run(sys.argv[1])
