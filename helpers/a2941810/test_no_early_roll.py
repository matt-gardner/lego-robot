"""no_early_roll.of_new on real loop answers: a wrist turned 145 degrees after another piece was let go; the same with the short side shown blocked; and how many places of the loop it touches."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from no_early_roll import of_new

A = Path(os.environ['LEGO_PLANNER']) / 'loop/answered/trajectories'

if __name__ == '__main__':
    f = A / 'pile_1835/traj_26e974d6a29662b0f3d8'
    print('as it is', of_new('x', f, 'place', 0, None))
    doc = json.loads((f / 'trajectory.json').read_text())
    with tempfile.TemporaryDirectory(prefix='a294-') as home:
        g = Path(home) / 'pile_1835' / f.name
        g.mkdir(parents=True)
        (g / 'motion.npz').symlink_to((f / 'motion.npz').resolve())
        doc['correction']['tries'][-1]['twin'] = dict(wrist_deg=145, other_deg=-35, short_side_blocked='test', near_90=False)
        (g / 'trajectory.json').write_text(json.dumps(doc))
        print('short side blocked', of_new('x', g, 'place', 0, None))
    count = Counter()
    for name in ('answered', 'answered-held'):
        for r in map(json.loads, open(A.parent.parent / f'{name}.jsonl')):
            if r['command'] == 'place':
                count[r['source'], r.get('kind'), 'roll left out at first' if of_new('x', A / r['trajectory'], 'place', 0, None) else 'taught whole'] += 1
    for key, n in count.most_common():
        print(n, *key)
