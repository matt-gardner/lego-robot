"""In play: what do the plans say while the hand stands open at the piece, and does it come nearer to closing from plan to plan? usage: hover_plans.py FOLDER ..."""
import json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
from byheart import change, closes
from push_panel import hand
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
for folder in sys.argv[1:]:
    when, size, turn, runs, closed, tries, again, back = [], [], [], [], 0, 0, [], []
    for r in map(json.loads, open(P / folder / 'attempts/attempts.jsonl')):
        m, d = np.load(P / folder / 'attempts/motion' / f"{r['attempt']}.npz"), np.load(P / folder / 'attempts/decisions' / f"{r['attempt']}.npz")
        q, b, t, plans = np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float)[:, r['target'], :3], d['time_s'], d['plan_rad'].astype(float)
        up = np.flatnonzero(b[:, 2] > b[0, 2] + .015); end = up[0] if len(up) else len(q)
        tries += 1
        run = []
        for i in range(len(t)):
            f = min(int(round((t[i] - .5) * 30)) if 'time_s' not in m.files else int(np.argmin(abs(m['time_s'] - t[i]))), len(q) - 1)
            h = hand(q[f]) - b[f]
            if f < end and np.linalg.norm(h[:2]) < .03 and h[2] < .035 and q[f, 5] > -.05:
                c = closes(plans[i]); n = change(plans[i], 15); w = change(plans[i], min(c, 49))
                when.append(c); size.append(np.linalg.norm(n[:3])); turn.append(np.linalg.norm(n[3:])); again.append((np.linalg.norm(w[:3]), np.linalg.norm(w[3:]))); run.append(c)
        runs.append(len(run)); closed += any(c < 15 for c in run)
    when, again = np.array(when), np.array(again)
    print(folder, 'tries', tries, 'plans at the piece', len(when), '| the plan closes within 0.5 s', round((when < 15).mean(), 2), 'in 0.5-1 s', round(((when >= 15) & (when < 30)).mean(), 2), '1-1.6 s', round(((when >= 30) & (when < 50)).mean(), 2), 'not', round((when >= 50).mean(), 2),
          '| in the 0.5 s carried out: mm', np.percentile(size, [25, 50, 75]).round(1), 'deg', np.percentile(turn, [25, 50, 75]).round(1), '| until closing mm', np.percentile(again[:, 0], 50).round(1), 'deg', np.percentile(again[:, 1], 50).round(1), '| tries in which a carried-out plan closes', closed, '| plans per try at the piece, median', np.median(runs))
