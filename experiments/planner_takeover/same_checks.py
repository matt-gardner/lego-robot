"""Are the faster checks the same as the plain ones? Compares them on one recording. usage: same_checks.py RECORDING_FOLDER COUNT"""
from pathlib import Path
import sys
import time

import new_starts
import numpy as np

import in_picture
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
arm = new_starts.begin(E / 'data')
recording, count, rng = load_trajectory(Path(sys.argv[1]), piles=E / 'data/piles', robots=E / 'data/robot'), int(sys.argv[2]), np.random.default_rng(1)
target, poses, joints = recording.command['target_index'], recording['body_poses_xyz_wxyz'].astype(float), recording['joint_positions_rad'].astype(float)
scene = planner.Scene(recording.pile.part_bytes, poses[15], [])
obstacles = grasping.Obstacles(scene, target)


def plain_hits(self, links, moving, tree, touch):
    """As it was before."""
    for link, kind, position, turn, shapes, radius in self.shapes:
        if link not in moving:
            continue
        frame = links[link]
        origin, base = frame if isinstance(links, dict) else (np.asarray(frame[:3]), planner.rotation(frame[3:]))
        centre = origin + base @ position
        near = tree.query_ball_point(centre, radius)
        if not near:
            continue
        soft = touch and link in planner.FINGERS
        data, margin = shapes[soft], -self.touch if soft else planner.MARGIN
        local = (tree.data[near] - centre) @ (base @ turn)
        if kind == 'box':
            inside = (np.abs(local) <= data + margin).all(1)
        elif kind == 'mesh':
            inside = data.find_simplex(local) >= 0
        else:
            local[:, 2] -= np.clip(local[:, 2], -data[1], data[1])
            inside = np.linalg.norm(local, axis=1) <= data[0] + margin
        if inside.any():
            return True
    return False


fast_hits, cases = planner.Arm._hits, []
for k in range(count):  # Hands near the pile: about as they stand in the recording, shifted and turned a little.
    q = joints[rng.integers(15, len(joints))] + rng.normal(0, .12, 6)
    site = arm.site(q)
    cases.append((q, site[:3], planner.rotation(site[3:]), float(rng.uniform(-.17, 1.))))
found = {}
for name, function in (('plain', plain_hits), ('fast', fast_hits)):
    planner.Arm._hits, began = function, time.process_time()
    found[name] = [(arm.hits(q, obstacles.others), arm.hits(q, obstacles.others, touch=True), arm.hand_hits(site, turn, jaw, obstacles.beside), arm.hand_hits(site, turn, jaw, obstacles.own, False)) for q, site, turn, jaw in cases]
    print(name, 'hits', np.sum(found[name], axis=0).tolist(), 'of', count, 'seconds', round(time.process_time() - began, 1))
print('differ', sum(a != b for a, b in zip(found['plain'], found['fast'])))

view, looks = in_picture.View(arm, scene, target), {}
frames = rng.choice(len(joints), min(len(joints), max(20, count // 10)), replace=False)
fast_toward = in_picture.View.toward
for name, function in (('plain', lambda self, rays, poses: rays), ('fast', fast_toward)):
    in_picture.View.toward, began = function, time.process_time()
    looks[name] = [view.look(joints[k], poses[k]) for k in frames]
    print(name, 'looks', len(frames), 'seconds', round(time.process_time() - began, 1), 'with the piece in view', sum(at['visible'] > 0 for at in looks[name]))
print('differ', sum(a != b for a, b in zip(looks['plain'], looks['fast'])))
