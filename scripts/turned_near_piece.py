"""How far a policy's hand near the told piece is turned from the nearest of all grasps that fit there. Geometry only, saves no recordings.

usage: turned_near_piece.py DATA ATTEMPTS OUT.json [--processes 8]

Looks every half second of each stored grasp attempt, from the handover on, at moments when the point between the fingertips
is within ``NEAR`` of a grasp that fits. A grasp fits if the jaws find sides to hold, the open hand and the closing fingers
meet neither neighbours nor the table, and the arm reaches it and a height above it (grasp_continuation.fit). Whether it would
hold in the engine is not tested here.

For each moment: ``turn`` the least angle in the horizontal plane between the way the jaws close and that of any fitting
grasp, either way round; ``whole`` the least angle of the whole attitude, leaning included; ``chance`` what ``turn`` would be
on average for a hand turned at random; ``mm`` how far away the nearest fitting grasp is, whatever its turn.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path

from planner_takeover import read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.trajectory_data import load_trajectory
from waiting_at_piece import recording_folder

SETS = Path('/mnt/data/lego-planner-takeover/corrections')
EVERY, NEAR, STANDS = 15, .040, .020  # Camera frames, metres, metres a second.
OPEN = continuation.SHUT


def closing_way(turn):
    """The way the jaws close, seen from above, in radians modulo half a turn."""
    return math.atan2(turn[1, 0], turn[0, 0]) % math.pi


def between(a, b):
    apart = abs(a - b) % math.pi
    return min(apart, math.pi - apart)


def fitting(arm, scene, target, hand, joints, finer=True):
    """``[(site, quaternion, way)]`` of every grasp that fits, at most one place in each 4 mm for one attitude."""
    obstacles, found, seen = continuation.Obstacles(scene, target), [], set()
    for option in continuation.nearest_grasps(arm, scene, target, hand, joints, finer):
        key = (round(option[4], 3), round(option[5], 3), *np.round(option[1] / .004).astype(int))
        if key in seen:
            continue
        seen.add(key)
        if continuation.fit(arm, obstacles, option, joints) is not None:
            found.append((option[1], continuation.quaternion(option[2]), closing_way(option[2])))
    return found


def fitting_as_asked(arm, scene, target, hand, joints):
    """The usual grasps that fit, or the finer ones where there is none: the planner takes them in this order too, so an answer is measured against the same ones."""
    return fitting(arm, scene, target, hand, joints, finer=False) or fitting(arm, scene, target, hand, joints)


def study(job):
    args, attempt = job
    try:
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        trajectory = load_trajectory(recording_folder(args, attempt['recording']), piles=args.data / 'piles', robots=args.data / 'robot')
        target = trajectory.command['target_index']
        with np.load(attempt['motion'], allow_pickle=False) as file:
            joints, bodies, times, told = (file[key] for key in ('joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s', 'requested_joint_targets_rad'))
        first = int(np.searchsorted(times, attempt['first_s'])) if attempt['first_s'] else 0
        sites = np.array([arm.site(q) for q in joints])
        looks = []
        for i in range(first, len(joints), EVERY):
            if np.linalg.norm(bodies[i, target, :3] - sites[i, :3]) > .15:
                continue
            scene = planner.Scene(trajectory.pile.part_bytes, bodies[i].astype(float), trajectory.static_boxes)
            if np.linalg.norm(scene.clouds[target] - sites[i, :3], axis=1).min() > NEAR:
                continue
            grasps = fitting(arm, scene, target, sites[i], joints[i].astype(float))
            speed = np.linalg.norm(sites[i, :3] - sites[i - 3, :3]) / .1 if i > first + 2 else math.nan
            tick = min(len(told) - 1, round(times[i] / demo_recorder.DT))
            look = dict(s=round(float(times[i] - times[first]), 2), time_s=round(float(times[i]), 4), fits=len(grasps), stands=bool(speed < STANDS), open=bool(joints[i, 5] > OPEN and told[tick, 5] > OPEN))
            if args.grasps:
                look.update(hand=np.round(sites[i], 5).tolist(), piece=np.round(bodies[i, target], 5).tolist(), way_deg=round(math.degrees(closing_way(planner.rotation(sites[i, 3:]))), 1),
                            grasps=[[*np.round(site, 4).tolist(), *np.round(q, 4).tolist(), round(math.degrees(w), 1)] for site, q, w in grasps])
                if grasps:  # Positive is counterclockwise seen from above.
                    look['left_to_turn_deg'] = min(((math.degrees(w) - look['way_deg'] + 90) % 180 - 90 for _, _, w in grasps), key=abs)
            if grasps:
                away = [float(np.linalg.norm(site - sites[i, :3])) for site, _, _ in grasps]
                way, ways = closing_way(planner.rotation(sites[i, 3:])), [w for _, _, w in grasps]
                k = int(np.argmin(away))
                look.update(mm=round(away[k] * 1e3, 1), flat_mm=round(min(float(np.linalg.norm(site[:2] - sites[i, :2])) for site, _, _ in grasps) * 1e3, 1),
                            turn=round(math.degrees(min(between(way, w) for w in ways)), 1),
                            turn_at_nearest=round(math.degrees(between(way, ways[k])), 1),
                            whole=round(math.degrees(min(continuation.turn_between(q, sites[i, 3:]) for _, q, _ in grasps)), 1),
                            chance=round(math.degrees(np.mean([min(between(a, w) for w in ways) for a in np.linspace(0, math.pi, 60, endpoint=False)])), 1))
            looks.append(look)
        return dict(name=attempt['name'], pile=trajectory.doc['pile_id'], success=attempt.get('success'), looks=looks)
    except Exception as error:
        return dict(name=attempt['name'], error=f'{type(error).__name__}: {error}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--sets', type=Path, default=SETS)
    parser.add_argument('--most', type=int, help='only the first attempts, to try it out')
    parser.add_argument('--grasps', action='store_true', help='also write every fitting grasp (site xyz, attitude wxyz, closing way in degrees), the hand, the piece and the signed turn that is left')
    args = parser.parse_args()
    begins = {row['attempt']: (row['outcome'].get('late_start') or {}).get('time_s') for row in map(json.loads, (args.attempts / 'attempts.jsonl').read_text().splitlines())} if args.attempts.is_dir() else {}
    attempts = read_attempts(args.attempts)[:args.most]
    for row in attempts:
        row['first_s'] = next((s for name, s in begins.items() if row['name'].endswith(name) or Path(row['motion']).stem == name), None)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=20) as pool:
        rows = sorted(pool.imap_unordered(study, [(args, row) for row in attempts]), key=lambda row: row['name'])
    args.out.write_text(json.dumps(rows, indent=None if args.grasps else 1))
    bad = [row for row in rows if 'error' in row]
    print(args.attempts.name, len(rows), 'attempts;', len(bad), 'not studied:', sorted({row['error'] for row in bad})[:3])


if __name__ == '__main__':
    main()
