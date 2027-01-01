"""1. Where C-1's plans close against the nearest accepted grasp: too high, too early? 2. What the new answers of the loop teach at their own moment: how many rows until the jaws close, and how far the hand goes before. CPU. usage: closes_where.py"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

W, L = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'loop'
rows = [json.loads(line) for line in (W / 'plans-c1.jsonl').read_text().splitlines()]
out = []
for r in rows:
    planner = r['planner']
    accepted = np.array(r['accepted'] or np.zeros((0, 7)))
    at = np.array([planner['hand_m'], *accepted[:, :3]])
    turns = np.array([planner['hand_axes'], *(Rotation.from_quat(accepted[:, [4, 5, 6, 3]]).as_matrix() if len(accepted) else [])])
    need = np.linalg.norm(np.array(r['stands']['hand_m']) - at[0]) * 1e3
    for plan in r['model']:
        h, a = np.array(plan['hand_m']), np.array(plan['hand_axes'])
        deg = np.degrees(np.arccos(np.clip((np.einsum('nij,ij->n', turns, a) - 1) / 2, -1, 1)))
        mm = 1e3 * np.linalg.norm(at - h, axis=1)
        best = int(np.argmin(np.maximum(mm / 6, deg / 12)))
        out.append((need, plan['closes'] if plan['closes'] is not None else 99, 1e3 * (h[2] - at[best][2]), 1e3 * np.linalg.norm(h[:2] - at[best][:2]), deg[best], 1e3 * (r['stands']['hand_m'][2] - at[best][2])))
out = np.array(out)
print(f'C-1, {len(rows)} standing hands, 4 plans each. Never closes within the plan: {np.mean(out[:, 1] == 99):.0%}')
for name, own in (('all that close', out[out[:, 1] < 99]), ('close within rows 0-14', out[out[:, 1] < 15]), ('close later', out[(out[:, 1] >= 15) & (out[:, 1] < 99)]), ('hand stood over 10 mm above the grasp, all that close', out[(out[:, 1] < 99) & (out[:, 5] > 10)])):
    print(f'  {name}: {len(own)} plans | too high at the closing, median {np.median(own[:, 2]):+.1f} mm, over 5 mm {np.mean(own[:, 2] > 5):.0%}, over 10 mm {np.mean(own[:, 2] > 10):.0%}, too low over 5 mm {np.mean(own[:, 2] < -5):.0%} | beside {np.median(own[:, 3]):.1f} mm | turn {np.median(own[:, 4]):.0f} deg')
lines = [json.loads(line) for line in (L / 'answered.jsonl').read_text().splitlines()]
taken = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/loop-1/fresh.json').read_text())
drawn = {taken['about'][rid]['trajectory']: n for rid, n in taken['drawn'].items() if n and rid in taken['about']}
for name, some in (('all answers for grasps', lines), ('those drawn so far', [x for x in lines if x['trajectory'] in drawn])):
    g = [x for x in some if x['command'] == 'grasp' and x.get('frames')]
    wait = np.array([x['frames']['closes'] - x['frames']['start'] for x in g])
    turn, side = np.array([abs(x.get('turn_deg') or 0) for x in g]), np.array([abs(x.get('side_mm') or 0) for x in g])
    print(f'{name}: {len(g)} | rows until the jaws close: median {np.median(wait):.0f}, within 15 rows {np.mean(wait < 15):.0%}, 15-30 {np.mean((wait >= 15) & (wait < 30)):.0%}, later {np.mean(wait >= 30):.0%} | turn under 10 deg {np.mean(turn < 10):.0%}, 10-35 {np.mean((turn >= 10) & (turn <= 35)):.0%}, more {np.mean(turn > 35):.0%} | beside over 5 mm {np.mean(side > 5):.0%}')
