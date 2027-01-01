"""Is there a lower way to the same grasp? For answers of hands that have just closed on nothing, or are about to, and that the audit would refuse only as "long way round".

Such a hand stands beside the piece at its height, so a straight line to the grasp leads through the piece. Matt saw the planner lift the jaws a lot where "there's a pretty clear lateral move that would be strictly better" (24 December).
So what counts is whether a lower way exists (coordinator, 1 January): every lower one is carried out in the engine from the hand's own place, whatever geometry says of it. The answer is allowed if none works, its own way works again from there,
it is no longer than up, across and down, and rises at most ``MOST_RISE`` over the higher of its ends. If a lower one works, that one is saved instead.

usage: lower_ways.py OUT.jsonl FOLDER ... [--processes 2] [--save FOLDER]
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import traceback
import types

import stand_mass  # First: sets thread counts before numpy.
import numpy as np

import elsewhere
import flowing
import loop_answers
import place_error
from planner_takeover import Moment, at_frames, keep_correction
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.policy_trial import SETTLE_S
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/data/lego-planner-takeover/data')
SHUT, MOST_RISE, LOWER = -.05, 15., 1.  # Radians of the jaws below which they are shut; mm; mm that another way must stay lower to count as lower.
RISES, MANNERS = (0., .005, .010, .0125), ('opens on the way', 'opens first', 'turns first')
OPENS_S, PLACE_S = .25, 180.
BEFORE = 'closes empty'  # Name of the moment in a play just before the jaws close on nothing.
SAME = .0015, math.radians(1.5)  # Metres and radians between the recorded grasp and the same one found again.


class Careful(flowing.KeepsOthers, flowing.Flowing):
    pass


class StandingToPlace(stand_mass.Standing):
    """An episode that begins with the arm standing at ``q`` and is to bring the piece to ``goal``."""

    def __init__(self, arm, scene, target, q, goal):
        self.own_build, self.command, self.goal = True, 'place', list(map(float, goal))
        self.start(Demonstration(elsewhere.posed(arm, q), scene, 'place', target, dict(goal=np.asarray(goal, float)), saved=True), np.asarray(arm.world.arm_limits(), float))
        self.demo.arm = arm
        recorder = self.demo.recorder
        for _ in range(round(SETTLE_S / DT)):
            self._tick(recorder.request)
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            self._tick(recorder.request)
        self.begin(60.)


def shape(sites):
    """``dict(rise, way, over)`` of hand positions in metres: mm over the higher of the two ends, mm of way, and that way over up + across + down."""
    sites = np.asarray(sites, float)[:, :3] * 1e3
    top, first, last = sites[:, 2].max(), sites[0], sites[-1]
    way = float(np.linalg.norm(np.diff(sites, axis=0), axis=1).sum())
    corner = float(np.linalg.norm(last[:2] - first[:2]) + 2 * top - first[2] - last[2])
    return dict(rise=float(top - max(first[2], last[2])), way=way, over=way / max(corner, 1e-9))


def line(rise, steps=12):
    """``[(share across, height share)]`` of a way that goes up, across and down with rounded corners; the height share is 1 on top, -1 stands for the straight line between the ends."""
    u = np.linspace(0., 1., steps + 1)[1:]
    if not rise:
        return [(float(t), -1.) for t in u]
    return [(float(np.clip((t - .1) / .75, 0., 1.)), float(min(1., t / .25, (1 - t) / .25))) for t in u]


def course(arm, grasp, joints, rise, manner, limits):
    """Orders for the arm and jaws from ``joints`` to ``grasp``, the hand on a line that is straight or goes ``rise`` metres over the higher end, or None where the arm cannot. Nothing else is asked: carrying it out decides.

    Between two sets of joints the hand would swing in a bow, up to 10 mm higher than told, so it is put back onto the line at every point."""
    end, here = np.r_[grasp['at'], grasp['opened']], arm.site(joints)[:3]
    there, points, base = arm.site(end)[:3], [joints], joints
    if manner == 'turns first':
        turned = arm.ik(here, grasp['heading'], end, grasp['pitch'])
        if turned is None:
            return None
        base = np.r_[turned, end[5]]
        points.append(base)
    top = max(here[2], there[2]) + rise
    for across, high in line(rise):
        place = here + across * (there - here)
        if high >= 0:
            place[2] = (here if across < .5 else there)[2] * (1 - high) + top * high
        q = (1 - across) * base + across * end
        on = grasping.move_hand(arm, q, place - arm.site(q)[:3])
        if on is None:
            return None
        points.append(np.r_[on[:5], end[5]])
    points[-1] = end
    sites = [arm.site(q)[:3] for q in points]
    legs = [max(grasping.LEAST_S / 4, grasping.leg_seconds(np.abs(q1 - q0)[:5].max(), np.linalg.norm(after - before), last=False)) for q0, q1, before, after in zip(points, points[1:], sites, sites[1:])]
    way = grasping.quick_way(arm, [np.r_[q[:5], end[5]] for q in points], np.zeros(6), legs, grasping.OPEN_S * abs(end[5] - joints[5]))
    u = np.minimum(1., np.arange(1, len(way) + 1) * DT / min(.3, len(way) * DT / 2))
    way[:, 5] = joints[5] + (end[5] - joints[5]) * u ** 3 * (10 - 15 * u + 6 * u * u)
    if manner == 'opens first':
        u = np.arange(1, round(OPENS_S / DT) + 1) * DT / OPENS_S
        first = np.repeat(joints[None], len(u), axis=0)
        first[:, 5] += (end[5] - joints[5]) * u ** 3 * (10 - 15 * u + 6 * u * u)
        way[:, 5] = end[5]
        way = np.vstack([first, way])
    return np.clip(way, limits[:, 0], limits[:, 1])


def same_grasp(arm, scene, target, pose, joints):
    """The recorded grasp, found and fitted again, or None."""
    obstacles, near = grasping.Obstacles(scene, target), []
    for option in grasping.nearest_grasps(arm, scene, target, pose, joints):
        off = np.linalg.norm(option[1] - pose[:3]), grasping.turn_between(grasping.quaternion(option[2]), pose[3:])
        if off[0] < SAME[0] and off[1] < SAME[1]:
            near.append((off[0] + grasping.LEVER * off[1], option))
    for _, option in sorted(near, key=lambda row: row[0])[:5]:
        if (grasp := grasping.fit(arm, obstacles, option, joints)) is not None:
            return dict(grasp, cost=float(option[0]), pose=np.r_[option[1], grasping.quaternion(option[2])])
    return None


def check(folder, save=None):
    """``dict(allowed, why, rise_mm, over, control, tried, lower)``; ``lower`` is the folder of a saved lower answer. ``save``: where such answers go."""
    arm, recording = place_error.ARM, load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
    entry, doc, target = recording.doc['correction'], recording.doc, recording.command['target_index']
    begin, last = entry['decision_tick'], entry['tries'][-1]
    joints = recording['tick_joint_positions_rad'].astype(float)
    close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    own, start = shape([arm.site(q) for q in joints[begin:close + 1:10]]), joints[begin]
    row = dict(trajectory='/'.join(Path(folder).parts[-2:]), rise_mm=round(own['rise'], 1), over=round(own['over'], 2), way_mm=round(own['way'], 1), jaw=round(float(start[5]), 3), allowed=False, tried=[], lower=None)
    before = entry.get('play_moment') == BEFORE  # These have their jaws open a little still (coordinator, 1 January, 10:25Z).
    if start[5] >= SHUT and not before:
        return dict(row, why='the jaws are not shut')
    unfit = 'longer than up, across and down' if own['over'] > 1. else 'rises too high' if own['rise'] > MOST_RISE else None  # Then only a lower way can still be taught.
    poses = recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording['time_s'], begin * DT - 1e-6))].astype(float)
    walls = [tuple(wall) for wall in doc['static_boxes']]
    settled = np.asarray(demo_recorder.build_world(arm.robot, recording.pile.part_bytes, poses, walls).poses(), float)  # To a fixed point of the engine's rounding: bringing back the recorded ones bit for bit takes minutes.
    scene = planner.Scene(recording.pile.part_bytes, settled, walls)
    goal = doc['command']['goal_xy'] if doc['command']['phrase'] == 'place' else None  # A place is carried on to its goal, so that its answer stays one.
    trial = StandingToPlace(arm, scene, target, start, goal) if goal else stand_mass.Standing(arm, scene, target, start)
    now = np.asarray(trial.demo.world.poses(), float)
    if np.linalg.norm(now[:, :3] - poses[:, :3], axis=1).max() > stand_mass.STAYS:
        return dict(row, why='the pile moves from there')
    standing, pose = np.asarray(trial.demo.recorder.q[-1], float), np.asarray(last['grasp'], float)
    grasp = same_grasp(arm, planner.Scene(scene.parts, now, scene.walls), target, pose, standing)
    if grasp is None:
        return dict(row, why='its grasp is not found again')
    moment, slot, tick = Moment(trial), Slot(), len(trial.demo.recorder.requested)
    policy, hand = at_frames(trial.demo.recorder.requested, tick - 1, 50), arm.site(standing)

    def carry_out(way, rise):
        demo_recorder.ATTEMPT_LIMIT = PLACE_S if goal else stand_mass.ONE_TRY_S
        going = (loop_answers.CarefulPlace if goal else Careful)(slot.begin(moment), hand)
        report = going.run('small move', plan=dict(grasp, way=way, bend=rise, length=0.))
        q = np.asarray(going.recorder.q, float)
        phases = np.asarray(going.recorder.phases[tick:]) if hasattr(going.recorder, 'phases') else None
        demo_recorder.ATTEMPT_LIMIT = stand_mass.turning.PATIENT_S
        return going, report, q

    def measured(q, closes_at):
        return shape([arm.site(joint) for joint in q[tick:closes_at + 1:10]])
    # Its own way first: if even that fails from here, a failure of the others says nothing.
    told = recording['requested_joint_targets_rad'][begin:close].astype(float)
    _, report, _ = carry_out(told, own['rise'] * 1e-3)
    row['control'] = 'works' if report['success'] else str(report['why'])
    if not report['success'] and not unfit:
        return dict(row, why='its own way does not work again from there')
    for rise in RISES:
        if not unfit and rise * 1e3 > own['rise'] - LOWER:
            break
        for manner in MANNERS:
            way = course(arm, grasp, standing, rise, manner, trial.limits)
            if way is None:
                row['tried'].append(dict(rise_mm=rise * 1e3, manner=manner, result='out of reach'))
                continue
            if not arm.passes_itself([standing, *way[::25], way[-1]]):
                row['tried'].append(dict(rise_mm=rise * 1e3, manner=manner, result='the arm passes through itself'))
                continue
            told_rise = shape([arm.site(q) for q in way[::10]])['rise']
            going, report, q = carry_out(way, rise)
            result = 'works' if report['success'] else str(report['why'])
            tried = dict(rise_mm=rise * 1e3, manner=manner, told_rise_mm=round(told_rise, 1), way_s=round(len(way) * DT, 2), result=result)
            row['tried'].append(tried)
            if not report['success']:
                continue
            went = measured(q, min(len(q) - 1, tick + len(way)))
            tried.update(went_rise_mm=round(went['rise'], 1), went_over=round(went['over'], 2))
            if went['rise'] > own['rise'] - LOWER and not (own['over'] > 1. and went['way'] < own['way'] - LOWER):
                tried['result'] = 'works, but is no lower'
                continue
            saved = keep(save or Path(folder).parents[2] / 'lower', doc, recording, entry, target, going, report, policy, tick, tried)
            named = faults(saved)
            tried['audit'] = named
            if [name for name in named if name != 'long way round'] or named and (went['over'] > 1. or went['rise'] > MOST_RISE):
                tried['result'] = 'works, but the audit refuses it'
                continue
            return dict(row, lower=str(saved), why='a lower way works')
    return dict(row, allowed=not unfit, why=unfit or 'no lower way works')


def keep(out, doc, recording, entry, target, going, report, policy, tick, tried):
    label = f"{doc['pile_id']}-stand900-p{target}-{doc['trajectory_id'][5:13]}-{tried['rise_mm']:.0f}-{MANNERS.index(tried['manner'])}"
    kind = BEFORE if entry.get('play_moment') == BEFORE else 'after an empty closing'
    side = dict(entry.get('side') or {}, id=label, place=kind, way='stand', piece=int(target), own=None)
    extra = dict(moment=entry['moment'], state_repeats=True, policy_plan_rad=None, attempt=label, source_state='recording', made=kind, same_state=dict(id=label), side=side, flow='arrived', lower_way=dict(of=doc['trajectory_id'], **tried),
                 **{key: entry[key] for key in ('right_grasps', 'peeled') if key in entry})
    return keep_correction(types.SimpleNamespace(data=DATA, corrections=Path(out)), dict(name=label, recording=f"{doc['pile_id']}/none", late=None, weights=elsewhere.MADE_BY), recording, dict(decision=0, tick=tick, tries=[report], kind='small move'), going, policy, tick, None if doc['command']['phrase'] == 'place' else target, extra)


def faults(folder):
    """What the audit has against a recording."""
    import next_set_audit  # It imports this module's caller.
    return list(next_set_audit.study(dict(folder=str(folder), set='before-lift'))['named'])


def one(job):
    folder, save = job
    arm = place_error.ARM
    slanted = arm.slanted
    try:
        arm.slanted = json.loads((Path(folder) / 'trajectory.json').read_text())['command']['phrase'] == 'place'  # As for the answers to failed plays.
        return check(folder, save)
    except Exception as error:
        return dict(trajectory='/'.join(Path(folder).parts[-2:]), allowed=False, why=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()[-700:])
    finally:
        arm.slanted = slanted


def main():
    import loop_worker  # It imports this module.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    with multiprocessing.get_context('spawn').Pool(args.processes, loop_worker.begin, maxtasksperchild=10) as pool, args.out.open('a') as file:
        for row in pool.imap_unordered(one, [(folder, args.save) for folder in args.folders]):
            file.write(json.dumps(row, default=float) + '\n')
            file.flush()
            print(row['trajectory'], row['why'], row.get('rise_mm'), [(tried['rise_mm'], tried['manner'], tried['result'][:40]) for tried in row.get('tried', ())], row.get('trace', '')[-500:], flush=True)


if __name__ == '__main__':
    main()
