"""What a failed grasp lacked: turn, place, height, or only closing in time. usage: what_lacked.py DATA OUT LIST.json [--processes 8] [--most 8]

LIST: rows of planner_takeover.read_attempts with a ``group``. Each failure is repeated in the engine; at every half second at which the hand is within 40 mm of the nearest fitting grasp
(place plus 0.9 mm a degree) and does not hold the piece, some of these are carried out from there, followed by closing and lifting, with the unchanged check of success:

close    where the hand is
open     the same after opening the jaws as far as the nearest fitting grasp needs, up and down again at the same place: what all ways below do besides
turn     after turning the hand like that grasp; the place stays
level    after moving it level to that grasp; turn and height stay
height   after moving it up or down to that grasp's height; turn and level place stay
place    level and height, the turn stays
both     turn and place

What changes goes over the top: 25 mm up, across, down, so that the way itself does not decide; the jaws open as far as that grasp needs. First the moment nearest to a grasp is
tried in all ways, then, in order, the other moments (at most ``--most`` in all, evenly chosen) for ways that have not worked. OUT/NAME.json has every try.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import PATIENT_S, TRY_S, Moment, advance, decisions  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

WAYS, NEAR, OVER = ('close', 'open', 'turn', 'level', 'height', 'place', 'both'), .040, (.025, .015, .008)


class Change(continuation.Continuation):
    """Goes to ``goal`` (joints and jaw), if any, over the top, then closes and lifts."""
    goal = None

    def carry_on(self):
        recorder, arm = self.recorder, self.arm
        self.let_up()
        if self.goal is not None:
            recorder.phase, here = 'approach', np.asarray(recorder.request, float)
            for up in OVER:
                first, last = continuation.move_hand(arm, here, (0., 0., up)), continuation.move_hand(arm, self.goal, (0., 0., up))
                if first is not None and last is not None:
                    break
            else:
                raise demo_recorder.Failed('no way over the top')
            jaw = self.goal[5]
            recorder.move([np.r_[first, max(jaw, here[5])]], .5)
            recorder.move([np.r_[last, jaw]], .7)
            recorder.move([self.goal], .5)
            recorder.settle_at(self.goal)
            self.speed = np.zeros(6)
        super().carry_on()


def keep_way(arm, joints, way):
    """``joints`` with the wrist rolled so that the jaws close along ``way`` again after the hand was moved."""
    q = np.array(joints, float)
    for _ in range(4):
        left = (way - closing_way(planner.rotation(arm.site(q)[3:])) + math.pi / 2) % math.pi - math.pi / 2
        test = q.copy()
        test[4] += .05
        rate = ((closing_way(planner.rotation(arm.site(test)[3:])) - closing_way(planner.rotation(arm.site(q)[3:])) + math.pi / 2) % math.pi - math.pi / 2) / .05
        if abs(rate) < .1:
            return None
        q[4] += left / rate
    return q


def goals(arm, joints, grasp):
    """Joints for each way that changes something, None where the arm cannot."""
    hand, way = arm.site(joints), closing_way(planner.rotation(arm.site(joints)[3:]))
    away = grasp['site'] - hand[:3]
    found = {'open': np.array(joints, float)}
    turned = arm.ik(hand[:3], grasp['heading'], joints, grasp['pitch'])
    found['turn'] = turned
    for name, shift in (('level', away * [1, 1, 0]), ('height', away * [0, 0, 1]), ('place', away)):
        moved = continuation.move_hand(arm, joints, shift)
        moved = None if moved is None else keep_way(arm, np.r_[moved, joints[5]], way)
        if moved is not None:  # Rolling shifts the site a little.
            again = continuation.move_hand(arm, moved, hand[:3] + shift - arm.site(moved)[:3])
            moved = None if again is None else again
        found[name] = moved
    found['both'] = grasp['at']
    limits = np.asarray(arm.world.arm_limits(), float)[:5]
    return {name: None if q is None or (np.asarray(q)[:5] < limits[:, 0]).any() or (np.asarray(q)[:5] > limits[:, 1]).any() else np.r_[np.asarray(q)[:5], grasp['opened']] for name, q in found.items()}


def nearest(arm, trial):
    """The nearest grasp that fits and how far off the hand is, or None."""
    demo, joints = trial.demo, np.asarray(trial.demo.recorder.q[-1], float)
    scene, hand = planner.Scene(demo.scene.parts, np.asarray(demo.world.poses(), float), demo.scene.walls), arm.site(joints)
    if np.linalg.norm(scene.clouds[demo.target] - hand[:3], axis=1).min() > NEAR + .02:
        return None
    obstacles = continuation.Obstacles(scene, demo.target)
    for option in continuation.nearest_grasps(arm, scene, demo.target, hand, joints):
        if option[0] > .12:
            return None
        grasp = continuation.fit(arm, obstacles, option, joints)
        if grasp is not None:
            away = grasp['site'] - hand[:3]
            turn = (closing_way(option[2]) - closing_way(planner.rotation(hand[3:])) + math.pi / 2) % math.pi - math.pi / 2
            if np.linalg.norm(away) > NEAR:
                return None
            return dict(grasp, cost=float(option[0])), dict(cost_mm=float(option[0] * 1e3), turn_deg=math.degrees(turn), whole_deg=math.degrees(continuation.turn_between(continuation.quaternion(option[2]), hand[3:])),
                                                          level_mm=float(np.linalg.norm(away[:2]) * 1e3), height_mm=float(-away[2] * 1e3), jaw_deg=math.degrees(joints[5]), needs_jaw_deg=math.degrees(grasp['opened']))
    return None


def study(args, arm, attempt):
    trajectory = load_trajectory(args.data / 'trajectories' / attempt['recording'])
    start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    first = start.late['tick']
    with np.load(attempt['motion'], allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
    with np.load(attempt['plans'], allow_pickle=False) as file:
        taken = decisions(motion, {key: file[key] for key in ('time_s', 'plan_rad')}, first)
    trial, moments, begun = Slot().begin(start), [], None
    for number, (tick, _) in enumerate(taken):
        if tick >= len(motion['requested_joint_targets_rad']):
            break
        off = advance(trial, motion, tick)
        if off > 1e-6:
            raise RuntimeError(f'the attempt does not repeat at tick {tick}: {off}')
        begun = trial.demo.pose.copy() if begun is None else begun
        if continuation.both_jaws_press(trial.demo.recorder) or trial.demo.pose[2] - begun[2] > .005:
            continue
        found = nearest(arm, trial)
        if found:
            moments.append((number, tick, *found, Moment(trial)))
    row = dict(name=attempt['name'], group=attempt['group'], pile=trajectory.doc['pile_id'], kind=attempt['start_kind'], furthest=attempt['furthest'], decisions=len(taken), near=len(moments), looks=[dict(off, decision=n, s=(tick - first) * DT) for n, tick, _, off, _ in moments], tries=[])
    if not moments:
        return row
    best = min(range(len(moments)), key=lambda k: moments[k][3]['cost_mm'])
    order = [best] + [k for k in sorted(set(np.linspace(0, len(moments) - 1, min(args.most, len(moments))).round().astype(int).tolist())) if k != best]
    slot, worked = Slot(), set()
    for k in order:
        number, tick, grasp, off, moment = moments[k]
        joints = None
        for way in WAYS:
            if way in worked and k != best:
                continue
            going = Change(slot.begin(moment), np.zeros(7))
            joints = np.asarray(going.recorder.q[-1], float)
            if way != 'close':
                goal = goals(arm, joints, grasp)[way]
                if goal is None:
                    row['tries'].append(dict(decision=number, nearest=k == best, way=way, success=False, why='out of reach'))
                    continue
                going.goal = goal
            going.look()
            demo_recorder.ATTEMPT_LIMIT = TRY_S
            report = going.run('carry on')
            demo_recorder.ATTEMPT_LIMIT = PATIENT_S
            row['tries'].append(dict(decision=number, nearest=k == best, way=way, success=bool(report['success']), why=report['why']))
            if report['success']:
                worked.add(way)
    return row


def check(job):
    args, attempt = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        row = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), attempt)
        path = args.out / f"{attempt['group']}-{attempt['name']}.json"
        path.with_suffix('.partial').write_text(json.dumps(row, default=float))
        path.with_suffix('.partial').rename(path)
        return attempt['name'], f"{row['near']} near; at the nearest {[one['way'] for one in row['tries'] if one['success'] and one['nearest']]}; ever {sorted({one['way'] for one in row['tries'] if one['success']})}"
    except Exception as error:
        (args.out / f"{attempt['group']}-{attempt['name']}.failed").write_text(traceback.format_exc())
        return attempt['name'], f'{type(error).__name__}: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('list', type=Path)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--most', type=int, default=8)
    parser.add_argument('--first', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [(args, row) for row in json.loads(args.list.read_text())[:args.first] if not any((args.out / f"{row['group']}-{row['name']}{end}").exists() for end in ('.json', '.failed'))]
    print(len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=6) as pool:
        for name, line in pool.imap_unordered(check, todo):
            print(name, line, flush=True)


if __name__ == '__main__':
    main()
