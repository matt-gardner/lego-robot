"""In real attempts near the closing point / goal: is the aim of each single plan shifted, or does the shift build up? CPU. usage: aim.py FOLDER=command...

Reference: the hand of the recording when its jaw begins to close, or when its piece touches down. Only decisions with the hand within 40 mm of it.
For grasps only while the jaw is open and the piece has moved less than 5 mm; for places only while the piece is still held up.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).parent), '/Users/matt/lego-robot-play/src']
os.environ.setdefault('ONLY_CORRECTIONS', '1')
import numpy as np
from so101 import arm_planner as planner
from so101.arm_planner import rotation, surface_points
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

R, rng = Path(os.environ['LEGO_ROOT']) / 'data/trajectories', np.random.default_rng(0)


def parts(at, ref):
    u = ref[:2] / np.linalg.norm(ref[:2]); d = (at - ref) * 1e3
    return np.array([d[:2] @ u, d[2], d[1] * u[0] - d[0] * u[1]])


def show(name, v, p):
    v = np.array(v); own = defaultdict(list); [own[q].append(x) for q, x in zip(p, v)]
    m = np.array([np.mean(x, 0) for x in own.values()]); d = m[rng.integers(len(m), size=(2000, len(m)))].mean(1)
    print(f'   {name:46}' + ' '.join(f'{t} {m[:, c].mean():+5.1f} [{np.percentile(d[:, c], 2.5):+5.1f} {np.percentile(d[:, c], 97.5):+5.1f}]' for c, t in enumerate(('out', 'up', 'side'))))


for word in sys.argv[1:]:
    folder, command = word.split('='); F, rows, used = Path(folder), [], 0
    for r in map(json.loads, open(F / 'attempts.jsonl')):
        if r['command'] != command or not (F / 'decisions' / f"{r['attempt']}.npz").exists() or not (F / 'motion' / f"{r['attempt']}.npz").exists():
            continue
        t, z, m = load_trajectory(R / r['trajectory']), np.load(F / 'decisions' / f"{r['attempt']}.npz"), np.load(F / 'motion' / f"{r['attempt']}.npz")
        robot, i, got = robot_of(t), t.command['target_index'], t['tick_joint_positions_rad']
        if command == 'grasp':
            end = int(np.flatnonzero(t['tick_phase'] == 'close')[0])
        else:
            cloud = surface_points(t.pile.part_bytes[i]); low = np.array([(cloud @ rotation(x[3:]).T + x[:3])[:, 2].min() for x in t['body_poses_xyz_wxyz'][:, i]]) - planner.TABLE_Z
            up = np.flatnonzero(low > .005)
            if not len(up) or up[-1] + 1 >= len(low): continue
            end = int(t.observation_ticks[up[-1] + 1])
        aim, order = robot.hand(got[end]), robot.hand(t['requested_joint_targets_rad'][end])
        times, asked, used = np.asarray(m['time_s']), np.asarray(m['requested_joint_targets_rad']), used + 1
        first, opened = t['body_poses_xyz_wxyz'][min(int(np.searchsorted(t.observation_ticks, end)), len(t.observation_ticks) - 1), i], t['requested_joint_targets_rad'][end - 1][5]  # The piece and the open jaw in the recording.
        for d, s in enumerate(z['time_s']):
            f, k = int(np.abs(times - s).argmin()), int(round(s / .002)); pose = np.asarray(m['body_poses_xyz_wxyz'])[f, i]
            now = robot.hand(np.asarray(m['joint_positions_rad'])[f])
            if np.linalg.norm(now - aim) > .04 or k < 1 or k > len(asked): continue
            if command == 'grasp' and (np.linalg.norm(pose[:3] - first[:3]) > .005 or asked[k - 1][5] < opened - .1): continue
            if command == 'place' and (cloud @ rotation(pose[3:]).T + pose[:3])[:, 2].min() - planner.TABLE_Z < .005: continue
            plan = z['plan_rad'][d]
            back = robot.hand(np.asarray(m['joint_positions_rad'])[max(f - 6, 0)])
            before = robot.hand(asked[k - 1])
            rows.append(dict(attempt=r['attempt'], ok=r['success'], now=parts(now, aim), asked=parts(before, order), first=parts(robot.hand(plan[0]), before), still=np.linalg.norm(now - back) < .004,
                             half=parts(robot.hand(plan[14]), order), far=parts(robot.hand(plan[49]), order), lead=parts(robot.hand(z['applied_before_rad'][d]), before), joints=np.degrees(plan[49] - t['requested_joint_targets_rad'][end])[:5], jaw=np.degrees(plan[:, 5]).min()))
    print(f'\n== {folder} {command}: {used} attempts, {len(rows)} decisions near, from {len({r["attempt"] for r in rows})} attempts')
    for title, keep in (('all', lambda r: True), ('standing', lambda r: r['still']), ('failed, standing', lambda r: r['still'] and not r['ok'])):
        own = [r for r in rows if keep(r)]; p = [r['attempt'] for r in own]
        if len(set(p)) < 4: continue
        print(f'  {title}: {len(own)} decisions, {len(set(p))} attempts (each attempt counts once)')
        for key, text in (('now', 'hand now, against the right place'), ('asked', 'target now, against the right target'), ('first', 'first planned target minus target now'), ('half', 'plan after 0.5 s against the right target'), ('far', 'plan after 1.7 s against the right target'), ('lead', 'weight lead on the order')):
            show(text, [r[key] for r in own], p)
        x = np.array([np.r_[r['now'], r['half'] - r['asked']] for r in own])
        for c, name in enumerate(('out', 'up', 'side')):
            slope, start = np.polyfit([r['asked'][c] for r in own], [(r['half'] - r['asked'])[c] for r in own], 1)
            print(f'      {name}: a plan moves the target by {start:+.1f} mm {slope:+.2f} x (offset now) in 0.5 s, so it comes to rest at {-start / slope if slope else 0:+.1f} mm')
        print('      joints, plan after 1.7 s minus right target, degrees (pan lift elbow wrist roll):', np.mean([r['joints'] for r in own], 0).round(1))
