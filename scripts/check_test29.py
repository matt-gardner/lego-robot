"""usage: check_test29.py [TEST.json]   (from /workspace/lego-test) Leaks, doubles, links and counts of the 29-pile test, and what difference it can show."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

B = Path('/mnt/data/lego-planner-takeover')
T = B / 'other-commands/EVALUATION-ONLY-test-29-piles'
rows = [dict(dict(name=i, seed=i), **r) for i, r in enumerate(json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else T / 'TEST.json').read_text()))]  # A list that is only drawn has no names yet.
piles = sorted({r['trajectory'].split('/')[0] for r in rows})
print(len(rows), 'starts on', len(piles), 'piles', Counter((r['command'], r['test_kind']) for r in rows))
print('piles with a grasp / a place:', *(len({r['trajectory'].split('/')[0] for r in rows if r['command'] == c}) for c in ('grasp', 'place')))
per = Counter((r['command'], r['trajectory'].split('/')[0]) for r in rows)
print('most per pile:', {c: max(n for (k, _), n in per.items() if k == c) for c in ('grasp', 'place')})
print('names twice:', len(rows) - len({r['name'] for r in rows}), '; seeds twice:', len(rows) - len({r['seed'] for r in rows}), '; same start twice:', len(rows) - len({(r['trajectory'], json.dumps(r['late'], sort_keys=True)) for r in rows}))
print('same piece, command and pile twice:', sum(n > 1 for n in Counter((r['trajectory'].split('/')[0], r['command'], r['target']) for r in rows).values()))
print('without a proof:', sum('proof' not in r for r in rows), '; not marked evaluation only:', sum('evaluation' not in str(r.get('use', '')).lower() for r in rows))
missing = [r['trajectory'] for r in rows if not (T / 'data/trajectories' / r['trajectory'] / 'trajectory.json').exists() or not (T / 'data/trajectories' / r['trajectory'] / 'motion.npz').exists()]
print('links that lead nowhere:', len(missing), missing[:3])

used = defaultdict(set)
links = B / 'results/content-audit/tools/data'
for name in ('links.json', 'ordinary.json'):
    for folder in json.loads((links / name).read_text())['link'].values():
        used[name].add(folder.rstrip('/').split('/')[-2])
for path in sorted(B.glob('other-commands/round-*-addition-*')):
    used['published sets'] |= {p.name for p in path.glob('data/trajectories/pile_*')} | {p.name for p in path.glob('trajectories/pile_*')}
print('piles checked in training data:', {k: len(v) for k, v in used.items()})
for name, some in used.items():
    print('   shared by name with', name + ':', sorted(some & set(piles)))


def content(pile):
    """The final poses, rounded to a hundredth of a millimetre: two piles that lie the same are the same pile."""
    path = B / 'data/piles' / pile / 'pile.json'
    if not path.exists():
        return None
    return hashlib.sha256(np.round(np.array(json.loads(path.read_text())['final_poses_xyzwxyz'], float)[:, :3], 5).tobytes()).hexdigest()


mine = {p: content(p) for p in piles}
others = {p: content(p) for some in used.values() for p in some if p not in mine}
known = {v for v in mine.values() if v}
print('piles whose content could be read:', len(known), 'of', len(piles), 'and', sum(v is not None for v in others.values()), 'of', len(others), '; same content as a training pile:', [p for p, v in others.items() if v in known])

# Mean parts found by test_power.py on the old test, if given: within a pile and between piles.
n = sum(r['command'] == 'grasp' for r in rows)
print('grasps', n, 'places', len(rows) - n)
error = np.sqrt(.281 / n + .0059 / len(piles))  # Parts within and between piles as test_power.py found them on the old test.
print(f'grasps: 90 % range of a difference +-{164.5 * error:.1f} points; seen 8 times of 10: {248.7 * error:.1f} points')
