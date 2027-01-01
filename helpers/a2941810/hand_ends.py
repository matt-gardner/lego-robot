"""Places that begin with the piece in hand: success, how far the piece ends from the goal, and whether it went towards the goal or just down. usage: hand_ends.py NAME [OTHER]      reads validation/hand-NAME
gone: the share of the way from the start to the goal that the piece went along that line (1 = to the goal, 0 = stayed as far as it was)."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

W, T = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles-in-hand'
test = {row['name']: row for row in json.loads((T / 'TEST.json').read_text())}


def read(name):
    out = {}
    for r in map(json.loads, open(W / f'validation/hand-{name}/attempts.jsonl')):
        m = np.load(W / f'validation/hand-{name}/motion/{r["attempt"]}.npz')
        piece, goal = m['body_poses_xyz_wxyz'][:, r['target'], :3] * 1e3, np.array(r['goal']) * 1e3
        begin = int(abs(np.rint(m['time_s'] / .002) - r['outcome']['late_start']['tick']).argmin())
        way = goal - piece[begin, :2]
        moved = piece[-1, :2] - piece[begin, :2]
        jaw = np.degrees(m['requested_joint_targets_rad'][r['outcome']['late_start']['tick']:, 5])
        out[r['start']] = dict(ok=bool(r['success']), kind=test[r['start']]['test_kind'], pile=r['pile'], began=float(np.linalg.norm(way)), ended=float(np.linalg.norm(piece[-1, :2] - goal)), gone=float(moved @ way / (way @ way)), beside=float(abs(moved[0] * way[1] - moved[1] * way[0]) / np.linalg.norm(way)),
                               opened=bool(jaw.max() > jaw[:50].min() + 5), high=float(piece[-1, 2] - piece[:, 2].min()))
    return out


names = [n for n in sys.argv[1:3]]
sets, rng = {n: read(n) for n in names}, np.random.default_rng(0)
for n, rows in sets.items():
    print(f'{n}: {len(rows)} of {len(test)} places with the piece in hand')
    for kind in ('lifted', 'way', 'close', None):
        some = [r for r in rows.values() if kind in (None, r['kind'])]
        if not some:
            continue
        e, g = np.array([r['ended'] for r in some]), np.array([r['gone'] for r in some])
        print(f'   {kind or "all":7} succeeded {sum(r["ok"] for r in some):2} of {len(some):2} | began {np.median([r["began"] for r in some]):4.0f} mm off, ended (25, 50, 75 of 100)', np.percentile(e, [25, 50, 75]).round(1).tolist(), f'| within 10 mm {np.mean(e <= 10):.0%} | gone, median {np.median(g):.2f} | beside the line, median {np.median([r["beside"] for r in some]):.0f} mm | never opened {sum(not r["opened"] for r in some)}')
if len(names) == 2:
    a, b = (sets[n] for n in names)
    both = [k for k in a if k in b]
    piles = {}
    for k in both:
        piles.setdefault(a[k]['pile'], []).append((a[k]['ok'] - b[k]['ok'], a[k]['ended'] - b[k]['ended']))
    own = [np.array(v, float) for v in piles.values()]
    again = np.array([np.concatenate([own[i] for i in rng.integers(len(own), size=len(own))]).mean(0) for _ in range(4000)])
    print(f'{names[0]} against {names[1]}, {len(both)} common: {100 * np.mean([a[k]["ok"] - b[k]["ok"] for k in both]):+.0f} points, 95% over {len(own)} piles', np.percentile(100 * again[:, 0], [2.5, 97.5]).round(0).tolist(), '| median distance at the end', round(float(np.median([a[k]['ended'] for k in both])), 1), 'against', round(float(np.median([b[k]['ended'] for k in both])), 1))
