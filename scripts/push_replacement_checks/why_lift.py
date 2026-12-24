"""Why the jaws could not go round on the table, for lifts with nothing within 30 mm. Arguments: recordings."""
import math, sys
from pathlib import Path
import open_lifts as o
import numpy as np
from so101 import arm_planner as p
c = o.c
arm = c.load_arm(str(o.D / 'robot' / c.ROBOT))


def why(q, start, cloud, centre, others):
    here, there = arm.site(q), arm.site(start)
    turned = lambda pose: 2 * math.atan2(pose[6], pose[3])
    first, last, z = turned(here), turned(there), there[2]
    height = round((here[2] - z) * 1e3, 1)
    if abs(here[2] - z) > p.SAME_HEIGHT:
        return f'hand at another height ({height} mm)'
    a, b = here[:2] - centre[:2], there[:2] - centre[:2]
    turn = p.turned_by(math.atan2(b[1], b[0]), math.atan2(a[1], a[0]))
    outline = np.linalg.norm(cloud[:, :2] - centre[:2], axis=1).max() + p.JAW_ROOM
    radius = max(np.linalg.norm(a) + .006, np.linalg.norm(b), outline if abs(turn) > .15 else 0.)
    count = max(1, int(abs(turn) * radius / .006))
    joints = []
    info = f'turn {math.degrees(turn):.0f} deg, radius {radius * 1e3:.0f} mm'
    for i, w in enumerate(np.linspace(0, turn, count + 1).tolist() + [None]):
        site = b if w is None else radius * np.array([[math.cos(w), -math.sin(w)], [math.sin(w), math.cos(w)]]) @ (a / np.linalg.norm(a))
        found = arm.ik([*(centre[:2] + site), z], first + p.turned_by(last, first) * min(1., i / count), joints[-1] if joints else q)
        if found is None:
            return f'out of reach at step {i}/{count}; {info}'
        joints.append(np.r_[found, p.CLOSED])
    own, tree = p.cKDTree(cloud), p.cKDTree(others)
    return dict(touches_target=not arm.clear(joints, own, touch=True), camera_hits_target=not arm.camera_clear(joints, own),
                touches_others=not arm.clear([q, *joints], tree, touch=True), camera_hits_others=not arm.camera_clear(joints, tree)), info


for name in sys.argv[1:]:
    folder = o.D / 'trajectories' / name
    t = o.load_trajectory(folder)
    phase, target = t['tick_phase'], int(__import__('json').loads((folder / 'trajectory.json').read_bytes())['command']['target_index'])
    change = np.flatnonzero(np.r_[True, phase[1:] != phase[:-1]])
    names = [str(phase[i]) for i in change]
    for k, n in enumerate(names):
        nxt = next((j for j in range(k + 1, len(names)) if names[j] == 'push'), None)
        if n != 'retract' or nxt is None:
            continue
        f = max(0, int(np.searchsorted(t.observation_ticks, change[k])) - 1)
        clouds = [p.surface_points(raw) @ p.rotation(b[3:]).T + b[:3] for raw, b in zip(t.pile.part_bytes, t['body_poses_xyz_wxyz'][f])]
        others = np.vstack([*(x for i, x in enumerate(clouds) if i != target), *(p.box_points(*w) for w in t.static_boxes)])
        own = clouds[target]
        near = p.cKDTree(others[:, :2]).query(own[:, :2])[0].min() * 1e3
        q, start = np.asarray(t['tick_joint_positions_rad'][change[k]], float), np.asarray(t['requested_joint_targets_rad'][change[nxt]], float)
        print(name, f'near {near:.0f} mm', why(q, start, own, p.box_centre(own), others), flush=True)
