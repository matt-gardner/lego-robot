"""Where grasps fail, from the saved motions alone: the hand at its first closing against the recording's grasp, both seen from the piece as it lies then.
usage: where_fail.py OUT.json      Reads validation/{converted-exact,exactg-exact,test29-converted,test29-exactg}."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model import seen_command as s
from so101.control_model.seen_scene import wrist_rig
from so101.trajectory_data import load_trajectory

rig, TEST = wrist_rig(), Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles'
KIND = {row['name']: row['test_kind'] for row in json.loads((TEST / 'TEST.json').read_text())}
turned = lambda pose: Rotation.from_quat(np.roll(pose[3:], -1))


def seen_from_piece(link, piece):
    """The place between the jaws and the hand's turn, in the piece's own frame."""
    return turned(piece).inv().apply(s.between_jaws(link, rig) - piece[:3]), turned(piece).inv() * turned(link)


def first_closing(jaw, start):
    """The first tick from ``start`` at which the jaw is told 5 degrees less than the widest it was told since. ``start``: when the hand came near, since it narrows its jaws to fit on the way."""
    widest = np.maximum.accumulate(jaw[start:])
    found = np.flatnonzero(jaw[start:] < widest - np.radians(5))
    return start + int(found[0]) if len(found) else None


out = []
for name, root in (('converted-exact', None), ('exactg-exact', None), ('test29-converted', TEST), ('test29-exactg', TEST)):
    folder = W / 'validation' / name
    for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
        if row['command'] != 'grasp':
            continue
        t = load_trajectory((root / 'data' if root else Path(os.environ['LEGO_ROOT']) / 'data') / 'trajectories' / row['trajectory'])
        m, target = np.load(folder / 'motion' / f"{row['attempt']}.npz"), row['target']
        kind = KIND[row['start']] if root else 'whole' if 'whole' in row['kind'] else 'beside' if 'beside' in row['kind'] else 'late'
        dt = t.doc['control_dt_s']
        close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
        k = int(abs(np.asarray(t.observation_ticks) - close).argmin())
        spot, hold = seen_from_piece(t['arm_poses_xyz_wxyz'][k][rig['link']], t['body_poses_xyz_wxyz'][k][target])
        time, arm, bodies = m['time_s'], m['arm_poses_xyz_wxyz'][:, rig['link']], m['body_poses_xyz_wxyz']
        ticks, start = np.rint(time / dt).astype(int), int((row['outcome'].get('late_start') or {}).get('tick') or 250)
        begin = int(abs(ticks - start).argmin())
        jaws = np.array([s.between_jaws(a, rig) for a in arm])
        now = np.array([turned(b[target]).apply(spot) + b[target][:3] for b in bodies])  # Where the recording would grasp the piece, wherever it lies now.
        far = np.linalg.norm(jaws - now, axis=1) * 1e3
        near = np.flatnonzero(far[begin:] < 40)
        shut = first_closing(m['requested_joint_targets_rad'][:, 5], int(ticks[begin + near[0]])) if len(near) else None
        moved = np.linalg.norm(bodies[:, :, :3] - bodies[begin][None, :, :3], axis=2) * 1e3
        lifted = (bodies[:, :, 2] - bodies[begin][None, :, 2]) * 1e3
        others = np.arange(bodies.shape[1]) != target
        got = dict(set=name, start=row['start'], kind=kind, ok=bool(row['success']), pieces=int(bodies.shape[1]), nearest_mm=float(far[begin:].min()), furthest=row['outcome'].get('furthest'), closes=shut is not None,
                   other_lifted=bool((lifted[begin:, others].max(0) > 25).any()), target_lift=float(lifted[begin:, target].max()))
        if shut is not None:
            i = int(abs(ticks - shut).argmin())
            place, turn = seen_from_piece(arm[i], bodies[i][target])
            apart = (hold.inv() * turn).as_rotvec(degrees=True)
            axis = turned(arm[i]).inv().apply(jaws[i] - arm[i][:3])
            axis /= np.linalg.norm(axis)
            roll = abs(apart @ axis) % 180
            gap = (jaws[i] - now[i]) * 1e3
            got.update(at_s=float((shut - start) * dt), planner_s=float((close - start) * dt), side_mm=float(np.hypot(*gap[:2])), height_mm=float(gap[2]), roll_deg=float(min(roll, 180 - roll)), tilt_deg=float(np.linalg.norm(apart - (apart @ axis) * axis)),
                       piece_pushed_mm=float(moved[i, target]), others_pushed=int((moved[i, others] > 5).sum()))
        out.append(got)
Path(sys.argv[1]).write_text(json.dumps(out))


def why(g):
    if g['ok']: return 'success'
    if g['nearest_mm'] >= 40: return 'never within 40 mm'
    if not g['closes']: return 'comes near, never closes'
    if g['side_mm'] > 15: return 'closes over 15 mm beside'
    if g['height_mm'] > 4: return 'closes 4 mm or more too high'
    if g['roll_deg'] > 25: return 'near, but turned >25 deg'
    if g['side_mm'] > 6: return 'closes 6-15 mm beside'
    return 'near and turned right, still fails'


mid = lambda rows, k: round(float(np.median([r[k] for r in rows])), 1) if rows else None
for name in dict.fromkeys(g['set'] for g in out):
    for kind in ('whole', 'beside', 'late'):
        rows = [g for g in out if g['set'] == name and g['kind'] == kind]
        for ok in (True, False):
            some = [g for g in rows if g['ok'] == ok]; shut = [g for g in some if g['closes']]
            if some:
                print(f"{name:17} {kind:6} {'works' if ok else 'fails'} {len(some):3} | first closing: side {mid(shut, 'side_mm')} mm, height {mid(shut, 'height_mm')}, roll {mid(shut, 'roll_deg')}, tilt {mid(shut, 'tilt_deg')} | after {mid(shut, 'at_s')} s, planner {mid(shut, 'planner_s')} | nearest {mid(some, 'nearest_mm')} mm | piece pushed {mid(shut, 'piece_pushed_mm')} mm, others pushed>5mm {mid(shut, 'others_pushed')} | lifted another {sum(g['other_lifted'] for g in some)}")
        print('     ', dict(Counter(map(why, rows))))
