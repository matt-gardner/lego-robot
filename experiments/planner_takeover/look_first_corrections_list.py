"""The blind corrections from home that are worth doing again as look first. usage: look_first_corrections_list.py ROWS.json OUT_DIR ORDINARY_LIST

ROWS: ``[{id, folder, kind}]`` of a collection's blind corrections, kind ``at home, standing`` for those that start like an ordinary grasp. Left out: what an audit names, reserved piles, and a second one of the
same start and piece, whether an ordinary grasp of ORDINARY_LIST or another correction: it would only be the same grasp again.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import other_targets
import numpy as np

E = Path('/mnt/data/lego-planner-takeover')
rows, out, ordinary = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3]).read_text().split()
faulty_ids = set((E / 'results/audit/round-4-B/faulty.txt').read_text().split())
faulty = {line.split()[0].split('/')[-1] for path in ('results/audit/final-drop-corrections.txt', 'results/content-audit/drop/FINAL-corrections.txt') for line in (E / path).read_text().splitlines() if line.strip()}
reserved, hashes = other_targets.reserved_piles(E / 'data')


def start(folder):
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        return doc, (doc['pile_id'], doc['command']['target_index'], hashlib.sha256(np.round(file['body_poses_xyz_wxyz'][0], 5).tobytes()).hexdigest())


have = {start(E / 'data/trajectories' / name)[1]: name for name in ordinary}
kept, skipped, why = [], {}, Counter()
for row in sorted((row for row in rows if row['kind'] == 'at home, standing'), key=lambda row: row['id']):
    folder = Path(row['folder'])
    doc, key = start(folder)
    reason = 'faulty' if row['id'] in faulty_ids or folder.name in faulty else 'reserved pile' if doc['pile_id'] in reserved or doc['pile_sha256'] in hashes or doc['correction'].get('use') else 'same start and piece as ' + have[key] if key in have else None
    if reason:
        skipped[row['id']] = reason
        why['same as an ordinary start' if reason.startswith('same') and not have[key].startswith('/') else 'same as another correction' if reason.startswith('same') else reason] += 1
        continue
    have[key] = str(folder)
    kept.append(dict(row, target=key[1], pile=key[0]))
kept = [kept[i] for i in np.random.default_rng(80).permutation(len(kept))]
out.mkdir(parents=True, exist_ok=True)
(out / 'list.txt').write_text(''.join(row['folder'] + '\n' for row in kept))
(out / 'wanted.json').write_text(json.dumps(kept, indent=0))
(out / 'skipped.json').write_text(json.dumps(skipped, indent=0))
print(len(kept), 'to do;', dict(why))
