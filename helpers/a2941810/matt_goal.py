"""Matt's orders on pile_0305: was the piece let go or lost, where, and did the hand go on afterwards? usage: matt_goal.py standard-c1"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from push_panel import hand

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
rows = {r['attempt']: r for r in json.loads(Path(f'standard-{sys.argv[1]}.json').read_text())}
for r in map(json.loads, open(P / sys.argv[1] / 'attempts/attempts.jsonl')):
    if 'matt-0305' not in r['start'] and not rows[r['attempt']]['step'].startswith('held: let go'):
        continue
    m, d = (np.load(P / sys.argv[1] / 'attempts' / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    i = max(int(np.searchsorted(t, float(d['time_s'][0]) - 1e-6)), 0)
    t, q, own = t[i:] - t[i], q[i:], b[i:, r['target'], :3]
    h, jaw = np.array([hand(x) for x in q]), np.degrees(q[:, 5])
    away, up = 1e3 * np.linalg.norm(own[:, :2] - np.asarray(r['goal']), axis=1), 1e3 * (own[:, 2] - own[0, 2])
    near = np.linalg.norm(own - h, axis=1) < .045
    held = near & (up > 12)
    if not held.any():
        print(r['start'], r['success'], 'never held')
        continue
    runs, k = [], 0
    while k < len(t):
        if held[k]:
            e = k
            while e + 1 < len(t) and held[e + 1]:
                e += 1
            if t[e] - t[k] > .5:
                runs.append((k, e))
            k = e
        k += 1
    said = []
    for k, e in runs:
        f = next((f for f in range(max(e - 10, k), len(t)) if jaw[f] > jaw[k:e + 1].min() + 6), None)  # The jaws open.
        said.append(f"held {t[k]:.1f}-{t[e]:.1f} s; " + (f"jaws open at {t[f]:.1f} s, {away[f]:.0f} mm from the goal" if f is not None and t[f] - t[e] < 3 else 'jaws not opened: lost') + (f", hand {1e3 * np.linalg.norm(h[f, :2] - np.asarray(r['goal'])):.0f} mm from it" if f is not None else ''))
    print(r['start'], 'OK' if r['success'] else 'no', '|', ' / '.join(said), f"| end {away[-1]:.0f} mm, hand to piece {1e3 * np.linalg.norm(h[-1] - own[-1]):.0f} mm, jaws {jaw[-1]:.0f} deg")
