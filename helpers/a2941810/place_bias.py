"""Hand's error at letting go, seen from the robot's base: farther out or nearer (+/-), left or right; and the limit a place is judged by. usage: place_bias.py SET"""
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

name = sys.argv[1]
why = {f['start']: f for f in json.loads((W / f'where-place-{name}.json').read_text())}
rows = [r for r in map(json.loads, open(W / 'validation' / name / 'attempts.jsonl')) if r['command'] == 'place' and why[r['start']]['why'] != 'grasp: never carried']
for r in rows:
    f = why[r['start']]
    m = np.load(W / 'validation' / name / 'motion' / f"{r['attempt']}.npz")
    piece, goal, base = m['body_poses_xyz_wxyz'][-1, r['target'], :2], np.array(r['goal']), m['arm_poses_xyz_wxyz'][0, 0, :2]
    out = (goal - base) / np.linalg.norm(goal - base)
    e = (piece - goal) * 1e3
    if np.linalg.norm(e) < 40:
        print(f"{r['start']} {'OK  ' if r['success'] else 'fail'} at the end: farther out {e @ out:+5.1f}, sideways {e @ np.array([-out[1], out[0]]):+5.1f} mm | failure: {r['outcome']['failure']} | measured", {k: round(v, 1) for k, v in r['outcome']['measured'].items()}, '|', f['why'])
