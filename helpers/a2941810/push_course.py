"""Course of each failed push: when the piece first moved, its way against the way it should go, strokes, stops, overshoot. Training piles. usage: push_course.py FOLDER ..."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from push_panel import hand

for name in sys.argv[1:]:
    out = Path(os.environ['LEGO_PLANNER']) / 'other-commands' / name / 'attempts'
    print(name, '| s = seconds; off = mm from the goal (piece origin, so up to some mm from the check); neighbours = other pieces moved over 5 mm')
    for won in (False, True):
        lines = []
        for r in map(json.loads, (out / 'attempts.jsonl').read_text().splitlines()):
            if r['command'] != 'push' or bool(r['success']) != won:
                continue
            with np.load(out / 'motion' / f"{r['attempt']}.npz", allow_pickle=True) as m:
                bodies, joints, times = m['body_poses_xyz_wxyz'][..., :3], m['joint_positions_rad'], m['time_s'] - m['time_s'][0]
            piece, goal = bodies[:, r['target'], :2], np.asarray(r['goal'], float)[:2]
            way = goal - piece[0]
            need = float(np.linalg.norm(way))
            along, across = (piece - piece[0]) @ way / need, (piece - piece[0]) @ np.array([-way[1], way[0]]) / need
            fast = np.linalg.norm(np.diff(piece, axis=0), axis=1) > .0003  # 9 mm/s
            gaps = np.flatnonzero(np.diff(np.r_[0, fast.astype(int), 0]))
            strokes = [(a, b) for a, b in gaps.reshape(-1, 2)]
            joined = []
            for a, b in strokes:
                if joined and a - joined[-1][1] < 10:
                    joined[-1][1] = b
                else:
                    joined.append([a, b])
            joined = [(a, b) for a, b in joined if np.linalg.norm(piece[min(b, len(piece) - 1)] - piece[a]) > .002]
            others = np.delete(np.linalg.norm(bodies[-1] - bodies[0], axis=1), r['target'])
            away = np.array([np.linalg.norm(hand(j) - b[r['target']]) for j, b in zip(joints, bodies)])
            lines.append(dict(start=r['start'], need=1000 * need, end_along=1000 * float(along[-1]), most_along=1000 * float(along.max()), across=1000 * float(across[-1]), final=r['outcome']['progress'].get('final_goal_error_mm', 0), best=r['outcome']['progress'].get('best_goal_error_mm', 0),
                              first=float(times[joined[0][0]]) if joined else np.nan, strokes=len(joined), total=float(times[-1]), others=int((others > .005).sum()), gone=bool((away[joined[0][0]:] > .12).any()) if joined else False, reach=float(times[np.argmax(away < .05)]) if (away < .05).any() else np.nan, pieces=r['pieces']))
        print(' WON' if won else ' FAILED', len(lines))
        if not lines:
            continue
        for key in ('need', 'end_along', 'across', 'first', 'reach', 'strokes', 'total', 'others'):
            print(f'   {key:10s} 10/50/90%', np.nanpercentile([x[key] for x in lines], [10, 50, 90]).round(1))
        print('   hand once 12 cm away after the first stroke', sum(x['gone'] for x in lines), '| never moved it', sum(x['strokes'] == 0 for x in lines))
        if not won:
            for x in sorted(lines, key=lambda x: x['final']):
                print('    ', x['start'][:14], ' '.join(f'{k} {x[k]:.0f}' for k in ('need', 'end_along', 'most_along', 'across', 'final', 'best', 'strokes', 'others', 'pieces')), f"first {x['first']:.1f}s of {x['total']:.1f}", 'left once' if x['gone'] else '')
