"""Take recordings out of an open set after looking at them. usage: take_out.py NAME REASON PILE_OR_ID ..."""
import hashlib
import json
from pathlib import Path
import sys

E = Path('/mnt/data/lego-planner-takeover')
name, reason, *out = sys.argv[1:]
results = E / 'results' / name
assert not (results / 'CLOSED').exists()
use = (results / 'use.txt').read_text().split()
gone = [key for key in use if any(key == one or key.startswith(one + '-') for one in out)]
assert len(gone) == len(out), gone
use = sorted(set(use) - set(gone))
hashes = {}
for path in (E / 'other-commands' / name / 'before-lift/trajectories').glob('*/*/trajectory.json'):
    doc = json.loads(path.read_text())
    hashes[doc['recording_id']] = doc['recording_sha256']
(results / 'use.txt').write_text(''.join(f'{key}\n' for key in use))
digest = hashlib.sha256(''.join(f'{key} {hashes[key]}\n' for key in use).encode()).hexdigest()
(results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
for file in ('kinds.json', 'frames.json', 'use.json', 'ways.json'):
    if (results / file).exists():
        rows = json.loads((results / file).read_text())
        (results / file).write_text(json.dumps({key: row for key, row in rows.items() if key not in gone}, indent=0))
with (results / 'taken-out-by-eye.txt').open('a') as file:
    file.writelines(f'{key} {reason}\n' for key in gone)
print(len(use), 'left; out', gone, digest)
