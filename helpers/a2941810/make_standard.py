"""The standard test (Matt, Dec 31): never-taught crowded piles, from rest and from poses like his, places as much as grasps, 30 s.
90 grasps of fresh-crowded-30 and the same 90 pieces told as places: goal 10-25 cm away, 15-26 cm from the robot, table free there. The recordings are 21f1f7ff's grasps; only the order in trajectory.json is another. Not proven as places.
usage: make_standard.py   -> other-commands/standard-30/{STARTS.json, data/trajectories, EVALUATION-ONLY.txt}"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.arm_planner import surface_points
from so101.trajectory_data import load_trajectory

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
O, rng = P / 'standard-30', np.random.default_rng(20261231)


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def goal_of(t):
    poses, own = np.asarray(t['body_poses_xyz_wxyz'][0], float), t.command['target_index']
    clouds = [surface_points(raw, .004) @ rotation(pose[3:]).T + pose[:3] for raw, pose in zip(t.pile.part_bytes, poses)]
    others, mine = np.concatenate([c[:, :2] for i, c in enumerate(clouds) if i != own]), clouds[own][:, :2]
    middle = (mine.min(0) + mine.max(0)) / 2
    radius = np.linalg.norm(mine - middle, axis=1).max()
    for _ in range(4000):
        far, way = rng.uniform(.10, .25), rng.uniform(0, 2 * np.pi)
        goal = middle + far * np.array([np.cos(way), np.sin(way)])
        if not .15 <= np.hypot(*goal) <= .26 or abs(np.arctan2(goal[1], goal[0])) > np.radians(80):
            continue
        if np.linalg.norm(others - goal, axis=1).min() < radius + .012:
            continue
        near = False
        for centre, half, quat in t.static_boxes:
            local = rotation(quat).T @ (np.r_[goal, 0.] - centre)
            near |= np.linalg.norm(np.maximum(np.abs(local[:2]) - half[:2], 0)) < radius + .015
        if not near:
            return [round(float(v), 5) for v in goal], far
    return None, None


(O / 'data/trajectories').mkdir(parents=True)
(O / 'EVALUATION-ONLY.txt').write_text('Never taught, no corrections from these plays. The standard test of every round (coordinator, Dec 31).\n')
source = json.loads((P / 'fresh-crowded-30/STARTS.json').read_text())
poses = [row['pose'] for row in json.loads((P / 'ways-d/STARTS.json').read_text())]
rows, fars, without = [], [], []
for k, row in enumerate(source):
    t = load_trajectory(P / 'fresh-crowded-30/data/trajectories' / row['trajectory'])
    old = P / 'fresh-crowded-30/data/trajectories' / row['trajectory']
    grasp = dict(row, name=f'std-g-{k:03}', limit_s=30., recordings='other-commands/rl-starts-1/data')
    rows.append(grasp)
    link = O / 'data/trajectories' / row['trajectory']
    link.parent.mkdir(exist_ok=True)
    shutil.copytree(old, link)
    goal, far = goal_of(t)
    if goal is None:
        without.append(row['trajectory'])
        continue
    fars.append(far)
    doc = json.loads((old / 'trajectory.json').read_text())
    sha = hashlib.sha256(f"{doc['recording_sha256']}:place:{goal}".encode()).hexdigest()
    doc.update(command=dict(phrase='place', target_index=doc['command']['target_index'], goal_xy=goal, goal_point='resting box centre'), recording_sha256=sha, trajectory_id=f'traj_{sha[:20]}',
               recording_id=f"{doc['pile_id']}-place-{doc['command']['target_index']}-{sha[:8]}", correction=dict(use='evaluation only, never taught; a grasp told as a place, not proven as one'))
    folder = O / 'data/trajectories' / doc['pile_id'] / doc['trajectory_id']
    folder.mkdir()
    shutil.copyfile(old / 'motion.npz', folder / 'motion.npz')
    (folder / 'trajectory.json').write_text(json.dumps(doc))
    rows.append(dict(grasp, command='place', goal=goal, trajectory=f"{doc['pile_id']}/{doc['trajectory_id']}", recording_id=doc['recording_id'], name=f'std-p-{k:03}', task_group=row['task_group'].replace('grasp', 'place'), seed=row['seed'] + 1000, proven=False, to_goal_mm=round(1e3 * far, 1)))
for command, letter in (('grasp', 'g'), ('place', 'p')):
    own = [r for r in rows if r['command'] == command]
    for n, i in enumerate(sorted(rng.permutation(len(own))[:30].tolist())):  # One piece in three also from a pose as on Matt's page.
        rows.append(dict(own[i], name=own[i]['name'] + '-any', seed=own[i]['seed'] + 2000, pose=poses[n % len(poses)]))
order = rng.permutation(len(rows))
(O / 'STARTS.json').write_text(json.dumps([rows[i] for i in order]))
print('STANDARD', Counter((r['command'], 'any' if 'pose' in r else 'rest') for r in rows), 'without a free goal', len(without), '| to the goal, mm, 10/50/90%', np.percentile(np.multiply(fars, 1e3), [10, 50, 90]).round())
