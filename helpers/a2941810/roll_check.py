"""If the wrist roll alone is held where it is, how far does the hand's point go astray, in windows that turn before the piece is seen? CPU, no rendering.
usage: roll_check.py [FRAMES.json]      Without the list: grasps that turn >= 15 deg from the start to the closing, windows of the first 60 % of that turn."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-seen/src')]
import numpy as np
from so101.control_model.seen_command import between_jaws
from so101.control_model.seen_scene import wrist_rig
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

rng, rig = np.random.default_rng(3), wrist_rig()
cur = lambda s: json.loads((s / 'revisions' / json.loads((s / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
sets = {'ordinary': (ROOT / 'data/sft-audited-20261226', ROOT / 'data/trajectories'), 'corrections': (ROOT / 'data/corrections/all-corrections-1/sft', ROOT / 'data/corrections/all-corrections-1/trajectories')}
lists = {n: json.loads(Path(p).read_text()) for n, p in zip(sets, sys.argv[1:])}
for name, (store, root) in sets.items():
    report = cur(store)
    held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
    rows = [(rid, r['trajectory']) for rid, r in sorted(report['recordings'].items()) if r['command'] == 'grasp' and r['trajectory'] not in held]
    if name in lists:
        rows = [r for r in rows if lists[name][r[0]]['blind']]
    found, used = [], 0
    for i in rng.permutation(len(rows)):
        rid, trajectory = rows[i]
        t = load_trajectory(root / trajectory)
        phase, q = np.asarray(t['phase']), np.asarray(t['joint_positions_rad'])
        busy = np.flatnonzero(np.char.find(phase.astype(str), 'close') >= 0)
        end = int(busy[0]) if len(busy) else 0
        first = t.doc['correction'].get('decision_tick', 0) if 'correction' in t.doc else 0
        first = int(np.searchsorted(t.observation_ticks, first)) + (0 if 'correction' in t.doc else 18)  # Without the settling of an ordinary recording.
        if end - first < 20:
            continue
        roll = np.degrees(q[first:end, 4])
        done = np.abs(roll - roll[0])
        if done[-1] < 15:
            continue
        if name in lists:
            last = lists[name][rid]['seen'] or lists[name][rid]['closes']
        else:
            last = first + int(np.argmax(done > .6 * done[-1]))
        if last <= first:
            continue
        used += 1
        robot, f = robot_of(t), int(rng.integers(first, last))
        ahead = np.arange(f, min(f + 51, end))
        both = []
        for g in ahead[::5]:
            still = q[g].copy()
            still[4] = q[f, 4]
            links = [robot.arm_fk(x) for x in (q[g], still)]
            points = [between_jaws(l[rig['link']], rig) for l in links]
            both.append((np.linalg.norm(robot.hand(q[g]) - robot.hand(still)) * 1e3, np.linalg.norm(points[0] - points[1]) * 1e3, abs(np.degrees(q[g, 4] - q[f, 4])), np.linalg.norm(robot.hand(q[g]) - robot.hand(q[f])) * 1e3))
        found.append(np.max(both, 0))
        if used == 200:
            break
    a = np.array(found)
    print(name, len(a), 'windows; largest within 50 steps, 10/50/90/max of 100')
    for j, what in enumerate(('hand point (grasp site) astray, mm', 'point between the jaws astray, mm', 'roll missed, deg', 'way of the hand itself, mm')):
        print('  ', what, np.percentile(a[:, j], [10, 50, 90, 100]).round(1).tolist())
    print('   under 5 mm:', (a[:, 0] < 5).mean().round(2), 'grasp site,', (a[:, 1] < 5).mean().round(2), 'between the jaws')
