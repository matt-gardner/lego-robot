"""What the model is told near the goal, in play and in training recordings: the goal's direction against the truth (goal 3 mm below the table, as the scene has it), and whether the piece counts as held. usage: told_near_goal.py SET"""
import json
import os
from pathlib import Path
import sys

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

from so101.control_model import seen_command as s
from so101.control_model.seen_scene import believe, jaws_of, wrist_rig
from so101.sft_view import current
from so101.trajectory_data import load_trajectory

rig, name, rng = wrist_rig(), sys.argv[1], np.random.default_rng(0)
F = W / 'validation' / name
why = {f['start']: f for f in json.loads((W / f'where-place-{name}.json').read_text())}
unit = s.IN_HAND / np.linalg.norm(s.IN_HAND)
angle = lambda a, b: np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
play, order, jaw_gap = [], set(), []
for r in map(json.loads, open(F / 'attempts.jsonl')):
    if r['command'] != 'place' or why[r['start']]['why'].startswith('grasp'):
        continue
    d, m = np.load(F / 'decisions' / f"{r['attempt']}.npz"), np.load(F / 'motion' / f"{r['attempt']}.npz")
    links, body, goal = m['arm_poses_xyz_wxyz'][:, rig['link']], m['body_poses_xyz_wxyz'][:, r['target'], :3], np.array([*r['goal'], -.003])
    order.add(tuple(map(str, d['roles'][0][:2])))
    for k, second in enumerate(d['time_s']):
        i = int(abs(m['time_s'] - second).argmin())
        mm, up = np.linalg.norm(body[i, :2] - goal[:2]) * 1e3, (body[i, 2] - body[0, 2]) * 1e3
        if up < 5 or np.linalg.norm(s.between_jaws(links[i], rig) - body[i]) > .06:
            continue
        origin, axes = s.camera_frame(links[i], rig)
        roles = list(map(str, d['roles'][k]))
        piece = d['entity_box'][k][roles.index('object'), :3]
        play.append((mm, angle(d['entity_box'][k][roles.index('destination'), :3], (goal - origin) @ axes), angle(piece, unit) < .05, angle((body[i] - origin) @ axes, unit), np.degrees(d['applied_before_rad'][k][5])))
play = np.array(play, float)
print('roles', order)
for low, high in ((0, 30), (30, 1000)):
    p = play[(play[:, 0] >= low) & (play[:, 0] < high)]
    print(f'play, piece in hand and lifted, {low}-{high} mm from the goal: {len(p)} decisions | goal direction off, degrees: median {np.median(p[:, 1]):.2f}, 90 of 100 {np.percentile(p[:, 1], 90):.2f} | counts as held {p[:, 2].mean():.0%} | piece really lies beside "between the jaws" by degrees, median {np.median(p[:, 3]):.1f}, 90 of 100 {np.percentile(p[:, 3], 90):.1f} | jaws told, degrees: 10, 50, 90 of 100', np.percentile(p[:, 4], [10, 50, 90]).round(1).tolist())
store = DATA / 'corrections/round-4-B-without-faulty/sft'
rows = [r for r in json.loads((store / 'revisions' / current(store) / 'collection.json').read_text())['recordings'].values() if r['command'] == 'place']
taught = []
for i in rng.permutation(len(rows))[:300]:
    t = load_trajectory(store.parent / 'trajectories' / rows[i]['trajectory'])
    links, bodies, jaws, own = np.array(t['arm_poses_xyz_wxyz'])[:, rig['link']], np.array(t['body_poses_xyz_wxyz']), jaws_of(t), t.command['target_index']
    belief, goal = s.Belief(float(t.joint_limits[5, 0])), np.array([*t.command['goal_xy'], -.003])
    for f in range(len(links)):
        believe(belief, bodies[f:f + 1, own], links[f:f + 1], rig, jaws[0][f:f + 1], jaws[1][f:f + 1])
        mm, up = np.linalg.norm(bodies[f, own, :2] - goal[:2]) * 1e3, (bodies[f, own, 2] - bodies[0, own, 2]) * 1e3
        if up >= 5 and np.linalg.norm(s.between_jaws(links[f], rig) - bodies[f, own, :3]) <= .06:
            origin, axes = s.camera_frame(links[f], rig)
            taught.append((mm, belief.held, angle((bodies[f, own, :3] - origin) @ axes, unit), np.degrees(jaws[1][f])))
taught = np.array(taught, float)
for low, high in ((0, 30), (30, 1000)):
    p = taught[(taught[:, 0] >= low) & (taught[:, 0] < high)]
    print(f'corrections (300 places), same: {low}-{high} mm: {len(p)} frames | counts as held {p[:, 1].mean():.0%} | piece beside by degrees, median {np.median(p[:, 2]):.1f}, 90 of 100 {np.percentile(p[:, 2], 90):.1f} | jaws told: 10, 50, 90 of 100', np.percentile(p[:, 3], [10, 50, 90]).round(1).tolist())
