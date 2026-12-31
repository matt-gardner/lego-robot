"""contact_truth.py ENGINE NAME TICKS(comma) LINK [K=V ...]: what the engine says about the finger on the target of a push, beside
the exact answer from the shapes alone (Minkowski difference of every two convex parts, no engine code). Lengths in mm.
Settings an engine does not report go in by the environment."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
import check_pushes as c
folder, name, ticks, link = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4])
recorder = c.use(Path(folder).resolve(), dict(x.split('=', 1) for x in sys.argv[5:]))
from so101 import arm_planner as planner
from so101.demo_recorder import rotation
from so101.trajectory_data import load_trajectory
np.set_printoptions(suppress=True, precision=3, linewidth=200)
t = load_trajectory(c.HOME / 'data/trajectories' / name)
arm = planner.Arm(str(c.HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json"))
target = t.command['target_index']
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def points(s):
    """Corners of one part in its body's frame, mm; round ones as 256-sided prisms (0.0001 mm off at 1.6 mm)."""
    pose, kind = s['pose'], s['kind']
    if kind == 'box': v = CORNERS * (s['half_extents_m'] if 'half_extents_m' in s else s['size'])
    elif kind in ('cylinder', 'annular_tube'):
        a = np.linspace(0, 2 * np.pi, 256, endpoint=False); r = s.get('radius_m', s.get('outer_radius_m'))
        v = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(256, z)] for z in (-s['half_length_m'], s['half_length_m'])])
    else: v = np.asarray(s.get('vertices_m', s.get('vertices')), float)
    return (v @ rotation(np.asarray(pose['quat'], float)).T + pose['xyz']) * 1e3


def gap(a, b):
    """Signed distance of two convex point sets, direction from a to b, and other directions within 0.005 mm of it (overlap only)."""
    a, b = (x[ConvexHull(x).vertices] for x in (a, b))
    h = ConvexHull((b[:, None] - a[None]).reshape(-1, 3))
    d = h.equations[:, 3]  # Normals point outwards; negative for all: the origin is inside, the two overlap.
    if d.max() <= 0:
        k = d.argmax()
        near = h.equations[d > d.max() - .005, :3]
        return d.max(), -h.equations[k, :3], np.unique(np.round(-near, 3), axis=0)
    v = h.points[h.vertices]  # Outside: nearest point of the hull, as non-negative weights that add up to one.
    big = 1e4
    w, _ = nnls(np.vstack([v.T, big * np.ones(len(v))]), np.r_[0, 0, 0, big])
    p = v.T @ w
    return np.linalg.norm(p), p / np.linalg.norm(p), np.empty((0, 3))


parts = [points(s) for s in json.loads(t.pile.part_bytes[target])['shapes']]
fingers = [points(s) for s in arm.robot.doc['description']['links'][link]]
scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
demo = recorder.Demonstration(arm, scene, 'push', target, dict(goal=t.command['goal_xy']), saved=True)
rec, me = demo.recorder, target + 1
for k, (phase, request) in enumerate(zip(t['tick_phase'], t['requested_joint_targets_rad'])):
    if k > max(ticks): break
    rec.phase, rec.request = str(phase), np.asarray(request, float)
    poses, hands = demo.world.poses()[target], demo.world.arm_poses()[link]  # Contacts of a tick belong to the poses before it.
    rec.tick()
    if k not in ticks: continue
    to = lambda pose, v: v @ rotation(np.asarray(pose[3:])).T + np.asarray(pose[:3]) * 1e3
    middle = np.asarray(poses[:3]) * 1e3
    print(f'== {name[:9]} tick {k}: target at', middle)
    for r in demo.world.impulse_ledger(body_id=me)['last_native_interval']['pairs']:
        mine = r['a'].get('body_id') == me and r['a']['kind'] == 'pile'
        other, sign = (r['b'], -1) if mine else (r['a'], 1)
        n = sign * np.asarray(r['normal_impulse_on_b_world_ns']) / .002
        if np.linalg.norm(n) > 1e-4:
            at = next((np.asarray(r[x], float) * 1e3 - middle for x in r if 'point' in x and r[x] is not None), None)
            print('   engine:', other['kind'], other.get('link_id', other.get('body_id')), 'load', round(float(np.linalg.norm(n)), 3), 'N direction', n / np.linalg.norm(n), 'at', at)
    found = []
    for i, f in enumerate(fingers):
        for j, p in enumerate(parts):
            A, B = to(hands, f), to(poses, p)
            if np.maximum(A.min(0) - B.max(0), B.min(0) - A.max(0)).max() < .3: found.append((*gap(A, B), i, j, A, B))
    for d, n, ties, i, j, A, B in sorted(found, key=lambda x: x[0])[:5]:
        top, low = (A @ n).max(), (B @ n).min()
        a, b = A[A @ n > top - .01], B[B @ n < low + .01]
        print(f'   true: finger part {i}, piece part {j}: gap {d:.4f} direction', n, '| finger corners there', len(a), 'about', a.mean(0) - middle, '| piece corners', (b - middle)[:4].tolist() if len(b) < 9 else (len(b), b.mean(0) - middle))
        if len(ties) > 1: print('         directions within 0.005 mm:', ties[:8].tolist())
