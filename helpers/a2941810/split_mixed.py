"""Of the older grasps check_look.py found: does what they teach begin at the common start, or later, after the model had moved the arm?"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.corrections import decision_frame
from so101.sft_view import current
from so101.trajectory_data import load_trajectory

found = json.loads((W / 'mixed-starts.json').read_text())
stores = {'blind-ordinary-look-first-20261227/ordinary.json': DATA / 'ordinary-look-first-20261227/sft', 'blind-round-4-B-look-first.json': DATA / 'corrections/round-4-B-look-first/sft'}
reports = {f: json.loads((s / 'revisions' / current(s) / 'collection.json').read_text())['recordings'] for f, s in stores.items()}
rows = {f: json.loads((W / f).read_text()) for f in stores}
out, moved, turns = {}, [], []
for rid, (file, turn) in found['wrong'].items():
    t = load_trajectory(stores[file].parent / 'trajectories' / reports[file][rid]['trajectory'])
    frame = decision_frame(t) if t.doc.get('correction') else 0
    q = np.degrees(np.array(t['joint_positions_rad']))
    way = float(np.abs(q[frame] - q[0])[:5].max())  # Without the jaws.
    kind = 'at the start' if way < 5 else 'later, arm moved 5 to 20 degrees' if way < 20 else 'later, arm moved 20 degrees or more'
    out[rid] = dict(file=file, turn=turn, frame=int(frame), way=way, kind=kind, corrected=bool(t.doc.get('correction')), to_go=rows[file][rid]['seen'] - int(frame))
print(Counter((r['kind'], 'correction' if r['corrected'] else 'ordinary') for r in out.values()))
for kind in sorted({r['kind'] for r in out.values()}):
    some = [r for r in out.values() if r['kind'] == kind]
    print(kind, len(some), '| turn before seeing, quartiles', np.percentile([abs(r['turn']) for r in some], [25, 50, 75]).round(1), '| frames from the decision until seen', np.percentile([r['to_go'] for r in some], [25, 50, 75]), '| decision frame', np.percentile([r['frame'] for r in some], [0, 50, 100]))
    print('   ', [k for k, r in out.items() if r['kind'] == kind][:3])
(W / 'mixed-split.json').write_text(json.dumps(out))
