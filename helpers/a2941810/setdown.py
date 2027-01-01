"""Is the short set-down in failed places the data, the arm or the policy? CPU only, reads only.

Signed distances in mm along the line from the robot base to the goal; minus is too near the base.
At the moment the piece comes to rest: piece against goal, hand (grasp site at the reached joints) against goal,
hand at the applied and at the requested joints against the reached one.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/matt/lego-robot-episodes/src')
from so101 import arm_planner as planner
from so101.arm_planner import rotation, surface_points
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory
P, D = Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path('/Volumes/App Storage/lego-robot-data/data')
W = Path(__file__).parent


class Arm:
    """Only where the links are, from the robot file's own description without shapes. ``check`` compares it with saved poses."""

    def __init__(self, path):
        import mujoco
        import xml.etree.ElementTree as X
        doc = json.loads(Path(path).read_text()); root = X.fromstring(doc['mjcf_source'])
        for top in list(root):
            if top.tag not in ('compiler', 'worldbody', 'default', 'option'): root.remove(top)
        for parent in root.iter():
            for child in list(parent):
                if child.tag in ('geom', 'camera', 'light', 'site', 'mesh', 'material') or (child.tag == 'body' and child.get('name', '').startswith(('object', 'target'))): parent.remove(child)
        for body in root.iter('body'):
            if body.find('inertial') is None: X.SubElement(body, 'inertial', pos='0 0 0', mass='1', diaginertia='1 1 1')
        for c in root.iter('compiler'): c.attrib.pop('meshdir', None); c.set('inertiafromgeom', 'false')
        self.mj, self.model = mujoco, mujoco.MjModel.from_xml_string(X.tostring(root, encoding='unicode')); self.data = mujoco.MjData(self.model)
        self.at = [self.model.joint(j['name']).qposadr[0] for j in doc['joints']]; self.site_at = np.array(doc['sites']['grasp']['xyz_m']); self.gripper = self.model.body('gripper').id

    def site(self, q):
        self.data.qpos[self.at] = q; self.mj.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.gripper] + self.data.xmat[self.gripper].reshape(3, 3) @ self.site_at

    def check(self, z):
        return max(float(np.linalg.norm(self.site(z['joint_positions_rad'][k]) - (z['arm_poses_xyz_wxyz'][k, 4, :3] + rotation(z['arm_poses_xyz_wxyz'][k, 4, 3:]) @ self.site_at))) for k in range(0, len(z['time_s']), 40)) * 1e3


arm = Arm(sys.argv[1])


def measure(t, z):
    """One place motion; None if the piece was never lifted."""
    i, goal = t.command['target_index'], np.asarray(t.command['goal_xy'], float)
    body, q, times = z['body_poses_xyz_wxyz'][:, i], z['joint_positions_rad'], z['time_s']
    cloud = surface_points(t.pile.part_bytes[i]); every = np.array([cloud @ rotation(b[3:]).T + b[:3] for b in body])
    low = every[:, :, 2].min(1) - planner.TABLE_Z; up = np.flatnonzero(low > .005)
    if not len(up) or up[-1] + 1 >= len(times): return None
    down = int(up[-1]) + 1; radial = goal / np.linalg.norm(goal)
    tick = min(int(round(times[down] / .002)), len(z['applied_joint_targets_rad'])) - 1
    hand, applied, asked = (arm.site(list(map(float, v)))[:3] for v in (q[down], z['applied_joint_targets_rad'][tick], z['requested_joint_targets_rad'][tick]))
    first = planner.box_centre(every[down])[:2]; last = planner.box_centre(every[-1])[:2]
    # Carried: median over the last second before set-down.
    carried = [arm.site(list(map(float, q[k])))[:2] - goal for k in range(max(down - 30, 0), down)]
    along = lambda v: float(np.dot(v[:2], radial) * 1e3)
    return dict(piece=along(first - goal), end=along(last - goal), hand=along(hand[:2] - goal), applied=along(applied - hand), asked=along(asked - hand),
                asked_z=float((asked - hand)[2] * 1e3), carried=float(np.median([along(c) for c in carried])), in_hand=along(first - hand[:2]), size=float(np.linalg.norm(first - goal) * 1e3), radius=float(np.linalg.norm(goal) * 1e3))


KEYS = ('piece', 'end', 'hand', 'in_hand', 'applied', 'asked', 'asked_z', 'size')
print('attempt', KEYS)
fails = []
for d in ('attempts-2', 'attempts-3'):
    for line in open(P / d / 'attempts.jsonl'):
        r = json.loads(line); p = (r['outcome'] or {}).get('progress') or {}
        if r['command'] != 'place' or p.get('best_goal_error_mm', 999) > 30 or p.get('most_lift_mm', 0) < 10 or r['attempt'] in ('p990a', 'p869a'): continue
        z = np.load(P / d / 'motion' / f"{r['attempt']}.npz"); m = measure(load_trajectory(D / 'trajectories' / r['trajectory']), z)
        if not fails: print('own kinematics against saved poses, largest difference in mm', round(arm.check(z), 4))
        if m: print(d[-1], r['attempt'], 'ok' if r['success'] else '--', *(f'{m[k]:+.1f}' for k in KEYS)); r['success'] or fails.append(m)
print('median of', len(fails), 'failures', *(f'{k} {np.median([m[k] for m in fails]):+.1f}' for k in KEYS), flush=True)
view = SftView(D / 'sft/revisions' / current(D / 'sft')); held = {view.report['segments'][k]['trajectory'] for k in view.report['validation_segments']}
names = sorted(r['trajectory'] for r in view.report['recordings'].values() if r['command'] == 'place' and r['trajectory'] not in held)
names = [names[i] for i in np.random.default_rng(0).permutation(len(names))[:400]]; found, bad = [], 0
for n in names:
    try: m = measure(t := load_trajectory(D / 'trajectories' / n), t)
    except Exception as e: bad += 1; bad < 4 and print(n, repr(e)[:200]); continue
    found.append(m) if m else None
print(len(found), 'training recordings,', bad, 'errors')
for k in KEYS:
    v = np.array([m[k] for m in found]); print(f'{k:8} mean {v.mean():+.2f} median {np.median(v):+.2f} sd {v.std():.2f} | 5..95% {np.percentile(v, 5):+.1f} {np.percentile(v, 95):+.1f} | standard error {v.std() / len(v) ** .5:.2f}')
v = np.array([m['piece'] for m in found]); print('share too near the base by more than 5 mm', (v < -5).mean(), 'too far', (v > 5).mean())
