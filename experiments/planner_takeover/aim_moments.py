"""The first closings of grasps in heaps of 40 and more, right and wrong ones, for a test of what a model takes for the told piece. usage: aim_moments.py DATA OUT.json ROUND [ROUND ...]     after first_error.py --quick and crowded.py --out

One row a closing (a2941810, 29 Dec): tick is where the last plan before it was made. off_mm: middle between the fingertips at the closing minus the told piece's nearest fitting grasp, x and y of the table; [dx, dy] null where none fits within
70 mm, then from_centre_mm counts from the middle of the piece. nearest_piece: the piece whose surface is nearest to that middle at the closing; both_jaws_on: pieces that both jaws touch within half a second after it. wrong as in crowded.STANDS:
beside over 4 mm, no fitting grasp near, or another piece gripped.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
import place_error
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from first_error import limited
from from_rest import Judge

E = Path('/mnt/data/lego-planner-takeover')
WRONG = {'beside', 'no fitting grasp near', 'grips another'}


def main():
    data, out, rows = Path(sys.argv[1]), Path(sys.argv[2]), []
    demo_recorder.engine(wheels=data / 'engine')
    place_error.ARM = arm = planner.Arm(str(data / 'robot' / ROBOT))
    found = [row for row in map(json.loads, (E / 'results/crowded/found.jsonl').read_text().splitlines()) if row['command'] == 'grasp' and row['pieces'] >= 40 and row['closed']]
    for number in sys.argv[3:]:
        folder = E / f'other-commands/dagger-{number}/attempts'
        lines = {line['attempt']: line for line in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines())}
        measured = {row['attempt']: row for row in map(json.loads, (E / f'results/crowded/rows-{number}.jsonl').read_text().splitlines())}
        for row in found:
            if row['run'] != f'dagger-{number}':
                continue
            line, look = lines[row['attempt']], measured[row['attempt']]['looks'][-1]
            own = E / f'other-commands/dagger-{number}/data'
            trajectory = next(folder for base in (own, data) if (folder := base / 'trajectories' / line['trajectory']).exists())
            recording = load_trajectory(trajectory, piles=data / 'piles', robots=data / 'robot')
            with np.load(folder / 'motion' / f"{row['attempt']}.npz") as file, np.load(folder / 'decisions' / f"{row['attempt']}.npz") as plans:
                joints, poses, times, told, starts = (file['tick_joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'].astype(float), file['time_s'], file['requested_joint_targets_rad'], plans['time_s'])
            first, target = round(float(starts[0]) / DT), line['target']
            shut = told[first:, 5] < grasping.SHUT
            close = first + int(np.flatnonzero(shut & ~np.r_[True, shut[:-1]])[0])
            tick = round(float(starts[look['k']]) / DT)
            assert tick <= close, row['attempt']
            now = poses[min(len(times) - 1, int(np.searchsorted(times, close * DT - 1e-6)))]
            scene, hand = planner.Scene(recording.pile.part_bytes, now, recording.static_boxes), arm.site(joints[close])
            at = limited(Judge(recording, target), now, joints[close]) if row['close'] else None
            nearest = min(range(len(scene.clouds)), key=lambda i: np.linalg.norm(scene.clouds[i] - hand[:3], axis=1).min())
            both = [{piece for tick_, touched in line['outcome']['touches']['rows'] if close <= tick_ <= close + 250 for link, piece, *_ in touched if link == finger and piece >= 0} for finger in (4, 5)]
            state = folder / 'states' / row['attempt']
            rows.append(dict(round=f'dagger-{number}', name=row['attempt'], pile=line['trajectory'].split('/')[0], pieces=row['pieces'], target=target, tick=tick, decision=look['k'], close_tick=close, recording=str(trajectory), motion=str(folder / 'motion' / f"{row['attempt']}.npz"),
                             decisions=str(folder / 'decisions' / f"{row['attempt']}.npz"), state=str(state) if state.exists() else None, aim='wrong' if WRONG & set(row['stands']) else 'right', stands=row['stands'], success=row['success'],
                             off_mm=[round(float(v) * 1e3, 1) for v in hand[:2] - np.asarray(at['site'][:2])] if at and at != 'slow' else None, from_centre_mm=[round(float(v) * 1e3, 1) for v in hand[:2] - scene.centre(target)[:2]],
                             nearest_piece=int(nearest), both_jaws_on=sorted(map(int, both[0] & both[1])), told_visible_pixels=look['pixels'], plan_aim=look['aim']))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(Counter((row['aim'], '80+' if row['pieces'] >= 80 else '40-79', row['success']) for row in rows))
    for aim in ('wrong', 'right'):
        some = [row for row in rows if row['aim'] == aim]
        off = [np.hypot(*row['off_mm']) for row in some if row['off_mm']]
        print(aim, len(some), 'off mm 10/50/90:', np.percentile(off, [10, 50, 90]).round(1), 'no fitting grasp', sum(row['off_mm'] is None for row in some), '; nearest piece is the told one', sum(row['nearest_piece'] == row['target'] for row in some), '; both jaws on the told one', sum(row['target'] in row['both_jaws_on'] for row in some),
              ', on another only', sum(bool(row['both_jaws_on']) and row['target'] not in row['both_jaws_on'] for row in some))


if __name__ == '__main__':
    main()
