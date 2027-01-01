"""Stages the continuation of the short test B: its full state at step 13,183, the same settings, on to step 13,483; only the stop lines change, and they judge the average. usage: stage_more_b.py"""
import json
import os
from pathlib import Path
import shutil
import subprocess

O = Path(os.environ['LEGO_ROOT']) / 'outputs'
old, new = O / 'test-150-B-weaker-pull', O / 'entity-sft-corrections-4-weaker-pull'
assert not new.exists(), 'staged already'
subprocess.run(['cp', '-cR', str(old), str(new)], check=True)  # A clone: takes no room until something changes.
for name in ('dashboard_sync.lock', 'local_process.json', 'remote_status.json', 'sync_status.json', 'sft_training.json', 'trainer.log', 'training/STOP', 'training/start_scores.json'):
    (new / name).unlink(missing_ok=True)
prepared = json.loads((new / 'prepared.json').read_text().replace(str(old), str(new)))
argv = prepared['argv']
for flag, value in (('--stop-if-grasps-worse', '0.12'), ('--stop-if-unsteady', '1.3')):
    at = [i for i, part in enumerate(argv) if part == flag]
    assert len(at) == 1, flag
    argv[at[0] + 1] = value
argv.append('--stop-on-average')
(new / 'prepared.json').write_text(json.dumps(dict(prepared, argv=argv), indent=2))
(new / 'parent-receipt.json').write_text(json.dumps(dict(continues=str(old), step=13183, first=json.loads((old / 'parent-receipt.json').read_text())), indent=2))
before = json.loads((old / 'prepared.json').read_text())['argv']
print('settings that differ:', [(a, b) for a, b in zip([p.replace(str(old), '<out>') for p in before], [p.replace(str(new), '<out>') for p in argv])if a != b], 'and at the end', argv[len(before):])
print('other keys of prepared.json with the old path:', [k for k, v in prepared.items() if k != 'argv' and str(old) in json.dumps(v)])
print(sorted(p.name for p in new.iterdir()), sorted(p.name for p in (new / 'training').iterdir()), shutil.disk_usage(new).free // 10 ** 9, 'GB free')
