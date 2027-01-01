"""Lessons already made, planned again from the same starts with the planner of this checkout, against the stored answer. For comparing two versions of the planner.

usage: again.py OUT.jsonl WORK LESSON_FOLDER ... [--processes 2]      with PYTHONPATH=src:scripts:experiments/planner_takeover of the checkout that is asked, started in it

Answers to plays: the play is carried out again in the engine up to the decision and asked as the loop worker asks (``loop_worker.ask``, with its audit).
Standing hands of the makers: the arm is put at the recorded joints beside the recorded pile, stands half a second and is asked once, as ``stand_mass.py`` does. What its maker drew at random is not drawn again, so the start may differ by what settles in that time (``start_mm``).
Hands that were still coming down are refused: their start has speed, which is not put back here. WORK holds new answers to plays; nothing else is written.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import types

import loop_worker  # First: sets thread counts before numpy.
import numpy as np

import place_error
from planner_takeover import Moment
import stand_mass
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.episodes import Slot
from so101.trajectory_data import load_trajectory

LOOP, DATA = loop_worker.DATA / 'loop', loop_worker.DATA / 'data'
KEYS = 'kind', 'success', 'why', 'way_s', 'bend_mm', 'pushed_mm', 'grasp', 'goal_error_mm'


def short(tried):
    return {key: tried[key] for key in KEYS if key in tried}


def apart(one, other):
    """Millimetres and degrees between two grasps."""
    if not one or not other:
        return None
    one, other = np.asarray(one, float), np.asarray(other, float)
    return [round(float(np.linalg.norm(one[:3] - other[:3])) * 1e3, 1), round(math.degrees(grasping.turn_between(one[3:], other[3:])), 1)]


def of_play(entry, work):
    attempt = entry['policy']['attempt']
    with (LOOP / 'plays/attempts.jsonl').open() as file:
        line = next(row for row in map(json.loads, file) if row['attempt'] == attempt)
    name = entry['play_moment']
    row = loop_worker.ask(types.SimpleNamespace(loop=LOOP, work=work), line, (entry['policy']['decision'], name, None, name == 'after an empty closing'))
    if not row.get('saved'):
        return dict(result=row['result'], trace=row.get('trace'))
    tried = json.loads((Path(row['saved']) / 'trajectory.json').read_text())['correction']['tries']
    return dict(result=row['result'], tries=[short(one) for one in tried], audit=row['audit'], saved=str(row['saved']))


def of_standing(folder, entry):
    arm, recording = place_error.ARM, load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
    arm.slanted = False
    tick, target = entry['decision_tick'], recording.command['target_index']
    start = recording['tick_joint_positions_rad'][tick].astype(float)
    poses = recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording['time_s'], tick * DT - 1e-6))].astype(float)
    walls = [tuple(wall) for wall in recording.doc['static_boxes']]
    settled = np.asarray(demo_recorder.build_world(arm.robot, recording.pile.part_bytes, poses, walls).poses(), float)
    trial = stand_mass.Standing(arm, planner.Scene(recording.pile.part_bytes, settled, walls), target, start)
    now, q = np.asarray(trial.demo.world.poses(), float), np.asarray(trial.demo.recorder.q[-1], float)
    off = dict(start_mm=round(float(np.linalg.norm(arm.site(q)[:3] - arm.site(start)[:3])) * 1e3, 2), pile_mm=round(float(np.linalg.norm(now[:, :3] - poses[:, :3], axis=1).max()) * 1e3, 2))
    tries, _ = stand_mass.one_try(arm, Slot(), Moment(trial), arm.site(q), None)
    return dict(off, result='works' if tries and tries[-1]['success'] else 'planner fails: ' + str(tries[-1]['why'] if tries else 'nothing tried')[:80], tries=[short(one) for one in tries])


def one(job):
    folder, work = job
    loop_worker.MOMENT_S = 400  # Processor's seconds. The worker's own 90 can cut off on a busy machine what was done in time then.
    doc, began = json.loads((folder / 'trajectory.json').read_text()), time.process_time()
    entry, row = doc['correction'], dict(trajectory=f"{doc['pile_id']}/{doc['trajectory_id']}", command=doc['command']['phrase'])
    stored = entry['tries'][-1]
    row.update(source='play' if entry.get('policy') else 'maker', moment=entry.get('play_moment') or entry['made'], stored=short(stored))
    loop_worker.restored()
    try:
        if row['source'] == 'play':
            row.update(of_play(entry, work))
        elif 'down' in entry['made']:
            row.update(result='not asked: the hand was still coming down')
        else:
            row.update(of_standing(folder, entry))
        if row.get('tries'):
            row['grasp_apart_mm_deg'] = apart(row['tries'][-1].get('grasp'), stored.get('grasp'))
    except Exception as error:
        row.update(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-800:])
    return dict(row, seconds=round(time.process_time() - began, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, loop_worker.begin, maxtasksperchild=10) as pool, args.out.open('a') as file:
        for row in pool.imap_unordered(one, [(folder, args.work) for folder in args.folders]):
            file.write(json.dumps(row, default=float) + '\n')
            file.flush()
            print(row['trajectory'], row['source'], row['moment'], '|', row['result'], row.get('grasp_apart_mm_deg'), row.get('audit'), row['seconds'], row.get('trace') or '', flush=True)


if __name__ == '__main__':
    main()
