"""How long does the planner's hand stand open at the piece before the jaws are told to close, and in which phase? For the hovering (Dec 31). CPU. usage: waits.py corrections SET | ordinary   [COUNT]"""
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def look(folder):
    from push_panel import hand
    from so101.trajectory_data import load_trajectory
    t = load_trajectory(folder)
    told, ticks = np.asarray(t['requested_joint_targets_rad'], float), np.asarray(t.observation_ticks)
    phases, jaw = [str(x) for x in t['tick_phase']], told[:, 5]
    q, own = np.asarray(t['joint_positions_rad'], float), t.command['target_index']
    b = np.asarray(t['body_poses_xyz_wxyz'], float)[:, own, :3]
    up = np.flatnonzero(b[:, 2] > b[0, 2] + .01)
    end = ticks[up[0]] if len(up) else ticks[-1]
    # The last closing before the lift: the order to the jaws begins to fall.
    step = 50  # 0.1 s
    falls = [k for k in range(step, min(end, len(jaw) - step), 10) if jaw[k + step] < jaw[k] - .03 and jaw[k] > -.1]
    if not falls:
        return None
    close = falls[-1]
    while close - 10 > 0 and jaw[close] < jaw[close - 10] - .002:
        close -= 10
    # Back from there: how long has the order to the arm stood still (under 2 mm and 1 degree away from where it is at the closing)?
    there, at = hand(told[close]), close
    while at > 25 and np.linalg.norm(hand(told[at - 25]) - there) < .002 and np.abs(np.degrees(told[at - 25, :5] - told[close, :5])).max() < 1:
        at -= 25
    near = np.linalg.norm(there - b[max(np.searchsorted(ticks, close) - 1, 0)])
    names = Counter(phases[at:close])
    return dict(wait=(close - at) * .002, near=float(near), phases=names.most_common(2), whole=at <= 300, closing=phases[min(close + 25, len(phases) - 1)])


if __name__ == '__main__':
    R = Path(os.environ['LEGO_ROOT']) / 'data'
    from so101.sft_view import SftView, current
    if sys.argv[1] == 'corrections':
        root = R / 'corrections' / sys.argv[2]; store = root / 'sft'; count = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    else:
        root, store, count = R, R / 'sft-audited-20261226', int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    report = SftView(store / 'revisions' / current(store)).report
    rows = [(rid, r['trajectory']) for rid, r in report['recordings'].items() if r['command'] == 'grasp']
    pick = np.random.default_rng(3).permutation(len(rows))[:count]
    rows = [rows[i] for i in pick]
    with Pool(6) as pool:
        found = pool.map(look, [root / 'trajectories' / name for _, name in rows], chunksize=8)
    kinds = defaultdict(list)
    for (rid, _), f in zip(rows, found):
        if f and f['near'] < .05:
            c = (report.get('corrections') or {}).get(rid) or {}
            kinds['all'].append(f)
            kinds[str(c.get('newest') or c.get('kind') or 'ordinary/older')].append(f)
    for name, own in sorted(kinds.items(), key=lambda x: -len(x[1])):
        w = np.array([f['wait'] for f in own])
        print(f'{name[:34]:34} {len(own):5} stands before closing, s, 10/50/90% {np.percentile(w, [10, 50, 90]).round(2).tolist()} | over 0.5 s {np.mean(w > .5):.0%} over 1 s {np.mean(w > 1):.0%} | phases', Counter(f['phases'][0][0] if f['phases'] else '-' for f in own).most_common(3), 'closing in', Counter(f['closing'] for f in own).most_common(2))
