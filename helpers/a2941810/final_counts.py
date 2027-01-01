"""The round-two training sets as they would be combined: counts without copies, and the ids to leave out. CPU, reads only. usage: final_counts.py [LIST-FOLDER of 05e6eddd]"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
B, W = Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path(__file__).parent
S = [f'grasp-{n}-20261225' for n in ('near-quick', 'attempts-remade-quick2', 'same-state-remade-quick2', 'same-state-new-piles-quick', 'attempts-4-quick', 'attempts-4-same-state-quick', 'close-now-final2', 'attempts-4-close-now', 'attempts-5', 'attempts-5-same-state', 'attempts-5-close-now')]
out = {(s, x['id']) for s, v in json.loads((B / 'results/round-two/twice-quick2.json').read_text())['leave_out'].items() for x in v}
roots = [(s, B / 'corrections' / s) for s in S] + [(Path(a).name, Path(a)) for a in sys.argv[1:]]
rows, seen, left = [], {}, []
for name, root in roots:
    files = sorted((root / 'trajectories').glob('pile_*/*/trajectory.json')); assert files, name
    for f in files:
        d = json.loads(f.read_text()); e = d['correction']
        if (name, d['trajectory_id']) in out: left.append((name, d['trajectory_id'])); continue
        key = d['pile_sha256'], d['motion_sha256'], e['decision_tick'], json.dumps(d['command'], sort_keys=True)
        if key in seen: left.append((name, d['trajectory_id'])); continue
        seen[key] = 1; rows.append((d['command']['phrase'], d['pile_id'], str(e.get('moment')), e['attempt'], name))
print(len(rows), 'recordings,', len({r[1] for r in rows}), 'piles;', len(left), 'copies out')
for c in ('grasp', 'place', 'push', 'view'):
    own = [r for r in rows if r[0] == c]
    if own: v = sorted(Counter(r[1] for r in own).values(), reverse=True); print(f'{c:5} {len(own):5} on {len(v):4} piles, ten fullest {sum(v[:10]) / len(own):.0%},', dict(Counter(r[2] for r in own)))
(W / 'final-left-out.json').write_text(json.dumps(left))
