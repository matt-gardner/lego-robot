"""Stud and tube pixels of every answer of the distance sets: work/sight-sets/rulers.jsonl, {trajectory, line, piece_px, stud_px, studs_clear, tube_px, tubes_clear}. usage: sight_rulers.py"""
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path

import numpy as np

import loop_worker as W
import place_error
import rulers
from so101 import arm_planner as planner
from so101.pile_state import load_pile

ROOT = W.DATA / 'work/sight-sets'


def one(rows):
    arm, out = place_error.ARM, []
    pile, view = load_pile(W.DATA / 'data/piles' / rows[0]['trajectory'].split('/')[0]), None
    for row in rows:
        folder = next(path for path in (Path(row['folder']), W.DATA / 'loop/answered/trajectories' / row['trajectory']) if path.exists())
        tick = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
        with np.load(folder / 'motion.npz') as file:
            joints = file['tick_joint_positions_rad'][tick].astype(float)
            poses = file['body_poses_xyz_wxyz'][int(np.searchsorted(file['time_s'], tick * .002 - 1e-6))].astype(float)
        view = view or rulers.Rulers(arm, planner.Scene(pile.part_bytes, poses, []))
        out.append(dict(trajectory=row['trajectory'], line=row['line'], place=row['place'], camera_mm=row['camera_mm'], **view.look(joints, poses, row['piece'])))
    return out


if __name__ == '__main__':
    done = {row['trajectory']: row for row in W.lines(ROOT / 'rulers.jsonl')} if (ROOT / 'rulers.jsonl').exists() else {}
    jobs = defaultdict(list)
    for row in W.lines(ROOT / 'good-sets.jsonl'):
        if row['trajectory'] not in done:
            jobs[row['trajectory'].split('/')[0]].append(row)
    with multiprocessing.get_context('spawn').Pool(3, W.begin, maxtasksperchild=3) as pool:
        for rows in pool.imap_unordered(one, jobs.values()):
            done.update({row['trajectory']: row for row in rows})
    (ROOT / 'rulers.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in done.values()))
    sets = defaultdict(list)
    for row in done.values():
        sets[row['line']].append(row)
    print(len(sets), 'sets; a ruler at every distance', sum(all(map(rulers.is_ruler, some)) for some in sets.values()), ', at some', sum(any(map(rulers.is_ruler, some)) for some in sets.values()), ', no stud or tube pixel at all', sum(not any(row['stud_px'] + row['tube_px'] for row in some) for some in sets.values()))
    for low, high in ((0, 75), (75, 90), (90, 110), (110, 140)):
        some = [row for row in done.values() if low <= row['camera_mm'] < high]
        clear = [max(row['studs_clear'], row['tubes_clear']) for row in some]
        print(f'grasp {low}-{high} mm from the camera:', len(some), 'clear 0 / 1 / 2 or more:', sum(c == 0 for c in clear), sum(c == 1 for c in clear), sum(c > 1 for c in clear), 'median pixels piece', np.median([row['piece_px'] for row in some]), 'studs+tubes', np.median([row['stud_px'] + row['tube_px'] for row in some]))
