"""Do hands that begin well turned turn away, or do they miss in place or height? usage: turns_away.py DATA OUT.json ATTEMPTS ... [--processes 4]

Looks every half second of each stored grasp attempt from the handover on, until something moves the piece by 2 mm. Of all grasps that fit there: ``turn``, the least angle between the
way the jaws close and that of a fitting grasp; ``mm``, how far the hand is from the nearest one that is turned like it (within 20 degrees), or from any; level and height apart.
Attempts of several folders that began from the same start with the same seed are compared pair by pair.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path

from planner_takeover import read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from same_starts import sign
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way, fitting

WELL = 15.  # Degrees off a fitting grasp that still hold.


def look(job):
    data, attempt = job
    demo_recorder.engine(wheels=data / 'engine')
    arm, recording = planner.Arm(str(data / 'robot' / ROBOT)), load_trajectory(data / 'trajectories' / attempt['recording'])
    with np.load(attempt['motion'], allow_pickle=False) as file, np.load(attempt['plans'], allow_pickle=False) as plans:
        time_s, joints, poses, begins = file['time_s'], file['joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'].astype(float), float(plans['time_s'][0])
    target, rows, first = recording.doc['command']['target_index'], [], int(np.argmin(np.abs(time_s - begins)))
    for k in range(first, min(len(time_s), first + 6 * 30 + 1), 30):  # Every second of the first six; the test of all grasps is slow.
        if np.linalg.norm(poses[k, target, :3] - poses[first, target, :3]) > .002:
            break
        hand, scene = arm.site(joints[k]), planner.Scene(recording.pile.part_bytes, poses[k], recording.static_boxes)
        found = fitting(arm, scene, target, hand, joints[k])
        if not found:
            continue
        now = closing_way(planner.rotation(hand[3:]))
        turns, sites = np.degrees([between(way, now) for _, _, way in found]), np.array([site[:3] for site, _, _ in found])
        like = turns <= max(20., turns.min() + 1)
        away = sites - hand[:3]
        near = int(np.where(like, np.linalg.norm(away, axis=1), np.inf).argmin())
        rows.append(dict(s=round(float(time_s[k] - time_s[first]), 2), turn=float(turns.min()), way=math.degrees(now), mm=float(np.linalg.norm(away[near]) * 1e3), level=float(np.linalg.norm(away[near, :2]) * 1e3), height=float(-away[near, 2] * 1e3), jaws=math.degrees(joints[k, 5])))
    return dict(name=attempt['name'], start=json.dumps([attempt['recording'], attempt['start_kind'], attempt['late']], sort_keys=True), kind=attempt['start_kind'], success=bool(attempt['success']), furthest=attempt['furthest'], rows=rows)


def middle(values):
    return np.percentile(values, [25, 50, 75]).round(1).tolist() if len(values) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    with multiprocessing.get_context('spawn').Pool(args.processes) as pool:
        for folder in args.attempts:
            if folder.name not in done:
                attempts, seeds = read_attempts(folder), [json.loads(line) for line in (folder / 'attempts.jsonl').read_text().splitlines()]
                seed_of = {row['attempt']: (row['number'], row['repeat'], row['seed']) for row in seeds}
                done[folder.name] = pool.map(look, [(args.data, attempt) for attempt in attempts], chunksize=2)
                for row, attempt in zip(done[folder.name], attempts):
                    row['key'] = json.dumps([row['start'], *next(seed_of[name] for name in seed_of if attempt['name'].endswith(name))])
    args.out.write_text(json.dumps(done))
    tables = {folder.name: {row['key']: row for row in done[folder.name] if row['rows']} for folder in args.attempts}
    shared = set.intersection(*(set(table) for table in tables.values()))
    well = {key for key in shared if next(iter(tables.values()))[key]['rows'][0]['turn'] <= WELL}
    print(len(shared), 'same starts;', len(well), f'begin with a hand within {WELL:.0f} degrees of a fitting grasp')
    ends = {}
    for name, table in tables.items():
        print('==', name)
        for words, keys in (('begin well turned', well), ('begin turned wrong', shared - well)):
            some = [table[key] for key in sorted(keys)]
            nearest = [min(row['rows'], key=lambda at: at['mm']) for row in some]
            ends[name, words] = {key: at for key, at in zip(sorted(keys), nearest)}
            soon = [next((at for at in reversed(row['rows']) if at['s'] <= 1.6), row['rows'][-1]) for row in some]
            turned = [float(np.degrees(between(math.radians(at['way']), math.radians(row['rows'][0]['way'])))) for row, at in zip(some, soon)]
            print(f"  {words}: {len(some)}, succeed {sum(row['success'] for row in some)}, never touched {sum(row['furthest'] == 'never touched the piece' for row in some)}")
            print('     degrees off a fitting grasp: at first', middle([row['rows'][0]['turn'] for row in some]), 'after 1.5 s', middle([at['turn'] for at in soon]), 'when nearest', middle([at['turn'] for at in nearest]), f"; over {WELL:.0f} when nearest {sum(at['turn'] > WELL for at in nearest)}; turned in 1.5 s", middle(turned))
            print('     when nearest: mm away', middle([at['mm'] for at in nearest]), 'level', middle([at['level'] for at in nearest]), 'above', middle([at['height'] for at in nearest]), '; within 5 mm', sum(at['mm'] <= 5 for at in nearest), '; within 5 mm and well turned', sum(at['mm'] <= 5 and at['turn'] <= WELL for at in nearest))
    names = list(tables)
    for other in names[1:]:
        for words in ('begin well turned', 'begin turned wrong'):
            a, b = ends[names[0], words], ends[other, words]
            for what in ('turn', 'level', 'height'):
                step = np.array([abs(b[key][what]) - abs(a[key][what]) for key in a])
                up, down = int((step > 1).sum()), int((step < -1).sum())
                print(f'{names[0]} -> {other}, {words}: {what} when nearest worse in {up}, better in {down}, p {sign(up, down) if up + down else 1:.3f}, middle change {np.median(step):+.1f}')


if __name__ == '__main__':
    main()
