"""Where places fail, from the saved motions. usage: where_place.py SET ...     Stages: grasp (never carried), lost on the way, let go beside or too high, never lets go.

Carried: the piece is 10 mm or more above where it lay and moves with the hand. Let go: the jaw is told 5 degrees or more wider than its narrowest while it was carried."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

from so101.control_model import seen_command as s
from so101.control_model.seen_scene import wrist_rig
from so101.trajectory_data import load_trajectory
from where_fail_parts import first_closing, seen_from_piece, turned

rig, TEST = wrist_rig(), Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles'
KIND = {row['name']: row['test_kind'] for row in json.loads((TEST / 'TEST.json').read_text())}
for name in sys.argv[1:]:
    folder, found, near = W / 'validation' / name, [], Counter()
    for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
        if row['command'] != 'place':
            continue
        t, m, target = load_trajectory(TEST / 'data/trajectories' / row['trajectory']), np.load(folder / 'motion' / f"{row['attempt']}.npz"), row['target']
        dt, time, arm, piece = t.doc['control_dt_s'], m['time_s'], m['arm_poses_xyz_wxyz'][:, rig['link']], m['body_poses_xyz_wxyz'][:, target]
        jaw = m['requested_joint_targets_rad'][:, 5]
        ticks, start = np.rint(time / dt).astype(int), int(row['outcome']['late_start']['tick'])
        begin = int(abs(ticks - start).argmin())
        jaws = np.array([s.between_jaws(a, rig) for a in arm])
        lift, apart = (piece[:, 2] - piece[begin, 2]) * 1e3, np.linalg.norm(jaws - piece[:, :3], axis=1)
        goal = np.linalg.norm(piece[:, :2] - np.asarray(row['goal']), axis=1) * 1e3
        carried = np.flatnonzero((lift[begin:] > 10) & (apart[begin:] < .06)) + begin
        planner_grasp = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
        k = int(abs(np.asarray(t.observation_ticks) - planner_grasp).argmin())
        spot, hold = seen_from_piece(t['arm_poses_xyz_wxyz'][k][rig['link']], t['body_poses_xyz_wxyz'][k][target], rig)
        now = np.array([turned(p).apply(spot) + p[:3] for p in piece])
        far = np.linalg.norm(jaws - now, axis=1) * 1e3
        one = dict(start=row['start'], kind=KIND[row['start']], ok=row['success'], pieces=m['body_poses_xyz_wxyz'].shape[1], started_mm=float(goal[begin]), ended_mm=float(goal[-1]), highest=float(lift[begin:].max()))
        if row['success']:
            why = 'works'
        elif len(carried) < 5:
            close = np.flatnonzero(far[begin:] < 40)
            shut = first_closing(jaw, int(ticks[begin + close[0]])) if len(close) else None
            if shut is None:
                why, one['grasp'] = 'grasp: never carried', 'never within 40 mm' if not len(close) else 'comes near, never closes'
            else:
                i = int(abs(ticks - shut).argmin())
                gap = (jaws[i] - now[i]) * 1e3
                one.update(side_mm=float(np.hypot(*gap[:2])), height_mm=float(gap[2]))
                why, one['grasp'] = 'grasp: never carried', 'closes over 15 mm beside' if one['side_mm'] > 15 else 'closes 4 mm or more too high' if gap[2] > 4 else 'near, still fails'
            near[one['grasp']] += 1
        else:
            last = int(carried[-1])
            usual = np.median(apart[carried])
            held = np.flatnonzero(abs(apart[carried[0]:] - usual) < .008) + carried[0]
            gone = np.flatnonzero(np.diff(held) > 6)  # A tenth of a second apart from the hand.
            end = int(held[gone[0]] if len(gone) else held[-1])
            narrow = jaw[ticks[carried[0]]:ticks[end] + 1].min()
            opened = jaw[max(ticks[end] - 150, 0):min(ticks[end] + 50, len(jaw))].max() > narrow + np.radians(5)
            one.update(carried_s=len(carried) / 60, parted_mm=float(goal[end]), parted_height=float(lift[end]), told_open=bool(opened), nearest_goal_mm=float(goal[begin:].min()), judged=row['outcome']['progress'].get('final_goal_error_mm'))
            stays = end > len(time) - 10
            why = ('keeps hold, within 15 mm of the goal' if goal[end] < 15 else 'keeps hold, goal not reached') if stays else ('lets go within 15 mm of the goal' if goal[end] < 15 else 'lets go over 15 mm beside it') if opened else 'slips out of the hand'
        found.append(dict(one, why=why))
    print('==', name, len(found), dict(Counter(f['why'] for f in found)), '| failed grasps:', dict(near))
    for kind in ('whole', 'beside', 'late'):
        print('  ', kind, dict(Counter(f['why'] for f in found if f['kind'] == kind)))
    for f in found:
        if not f['why'].startswith('grasp'):
            print('     ', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in f.items()})
    g = [f for f in found if 'side_mm' in f]
    print('   grasps that close and fail: side', np.median([f['side_mm'] for f in g]).round(1), 'height', np.median([f['height_mm'] for f in g]).round(1), len(g))
    (W / f'where-place-{name}.json').write_text(json.dumps(found))
