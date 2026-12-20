"""Lightweight inventory of ALL requested PLACE attempts, separate from verified suffix ledger."""
import collections, json, os, time
from datetime import datetime,timezone
from pathlib import Path
out=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/J');read=lambda p:json.loads(p.read_bytes())
def snapshot():
 rows=[]
 for p in sorted(out.glob('Jprep-place-*/manifest.json')):
  m=read(p);k=p.parent.name.replace('Jprep-place-','J-placeonly-');q=out/k/'manifest.json';suffix=read(q) if q.exists() else {}
  rows.append(dict(acquisition=m['id'],seed=m['seed'],split_group=m['split_group'],target=m['target_index'],part=m['target_part'],requested='place',acquisition_status=m['status'],preflight_reason=m.get('preflight_refusal',m.get('failure_reason')),acquisition_original_pass=m.get('original_behavior_pass'),acquisition_sha256=m.get('recording_sha256'),standalone_grasp_credit=False,suffix_id=suffix.get('id'),suffix_status=suffix.get('status'),suffix_sha256=suffix.get('recording_sha256'),suffix_original_pass=suffix.get('original_behavior_pass')))
 return dict(updated=datetime.now(timezone.utc).isoformat(),counts=dict(collections.Counter(r['acquisition_status'] for r in rows)),rows=rows,note='Preserves original failed and positive acquisitions separately. No acquisition alone is a completed PLACE. See progress.json for exact-replay-confirmed suffix behavior; not training qualification.')
if __name__=='__main__':
 while True:
  x=snapshot();tmp=out/f'acquisition_progress.{os.getpid()}.tmp';tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(out/'acquisition_progress.json');time.sleep(20)
