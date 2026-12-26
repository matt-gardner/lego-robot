"""usage: piles_ok.py SET_NAME ... ; training sets must avoid reserved piles, evaluation sets must use present validation piles."""
import json
from pathlib import Path
import sys
import other_targets as o
D = Path('/mnt/data/lego-planner-takeover/data')
R = Path('/mnt/data/lego-planner-takeover/corrections')
names, hashes = o.reserved_piles(D)
present = set(o.evaluation_piles(D))
print(len(names), 'reserved piles,', len(present), 'present validation piles', flush=True)
for s in sys.argv[1:]:
    ev = s.startswith('EVALUATION-ONLY')
    d = [json.loads(p.read_text()) for p in (R / s / 'trajectories').glob('*/traj_*/trajectory.json')]
    wrong = {x['pile_id'] for x in d if (x['pile_id'] not in present if ev else x['pile_id'] in names or x['pile_sha256'] in hashes)}
    print(s, len(d), 'recordings', len({x['pile_id'] for x in d}), 'piles; wrong piles', sorted(wrong), '; marked evaluation only', sum(x['correction'].get('use') == 'evaluation only' for x in d), flush=True)
