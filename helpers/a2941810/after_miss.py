"""After the first empty closing: does the hand go elsewhere, or does it try again where it stands? usage: after_miss.py FOLDER"""
import json, os, sys
from pathlib import Path
import numpy as np
from push_panel import hand
P, f = Path(os.environ['LEGO_PLANNER']) / 'other-commands', sys.argv[1]
S = json.loads(Path(f'standard-{f}.json').read_text())
for command in ('grasp', 'place'):
    own = [s for s in S if s['command'] == command and not s['own_order']]
    held = lambda s: s['first_hold_s'] is not None
    empty = [s for s in own if s['shuts']]
    at_once = [s for s in own if not s['shuts']]
    print(command, len(own), '| no empty closing', len(at_once), 'held', sum(map(held, at_once)), '| with one or more', len(empty), 'held later', sum(map(held, empty)), 'succeeded', sum(s['success'] for s in empty))
    way, turn, last, opened, rows, closed = [], [], [], [], [], []
    for s in empty:
        if held(s):
            continue
        m, d = (np.load(P / f / 'attempts' / k / f"{s['attempt']}.npz") for k in ('motion', 'decisions'))
        t, q, b = np.asarray(m['time_s'], float), np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)
        t = t - float(d['time_s'][0]); i = int(np.searchsorted(t, s['shuts'][0]['at'])); i = min(i, len(q) - 2)
        h = np.array([hand(x) for x in q[i:]])
        own_piece = b[i:, json.loads(str(json.dumps(0))) if False else 0]
        way.append(1e3 * np.percentile(np.linalg.norm(h[:, :2] - h[0, :2], axis=1), 90)); turn.append(np.degrees(np.percentile(np.abs(q[i:, 4] - q[i, 4]), 90))); opened.append(1e3 * (h[:, 2] - h[0, 2]).max()); closed.append(float((q[i:, 5] < np.radians(8)).mean()))
        rows.append(len(s['shuts']))
    q3 = lambda x: np.percentile(x, [25, 50, 75]).round(1).tolist()
    print('   never held after it:', len(way), '| way from there, mm (90% of the time within)', q3(way), '| wrist turned, deg', q3(turn), '| highest rise, mm', q3(opened), '| share of the rest of the play with jaws nearly shut (<8 deg)', q3(closed), '| under 10 mm away all the time', int(np.sum(np.array(way) < 10)), 'under 15', int(np.sum(np.array(way) < 15)))
late = [s for s in S if s['command'] == 'place' and s['first_hold_s'] is not None and not s['own_order']]
for low, high in ((0, 10), (10, 15), (15, 20), (20, 30)):
    o = [s for s in late if low <= s['first_hold_s'] < high]
    print(f'places held first at {low}-{high} s:', len(o), 'succeeded', sum(s['success'] for s in o), [s['step'] for s in o if not s['success']])
g = [s for s in S if s['command'] == 'place' and s['success']]
print('hold to end, s', np.percentile([s['end_s'] - s['first_hold_s'] for s in g], [10, 50, 90]).round(1))
