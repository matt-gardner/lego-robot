"""One of Matt's own runs on the play page, repeated in the engine, and the planner's answers from its moments. Only for runs he has named himself for training (31 Dec, 16:26Z: 20261231-162426-a053).

usage: play_answers.py DATA PLAY_FOLDER check                        how exactly the run repeats
       play_answers.py DATA PLAY_FOLDER OUT --at 2.5 3.5 ...          answers from these seconds (the last camera frame before each); OUT is a before-lift folder

The page builds the pile without walls as its recording begins and moves the arm by the orders in motion.npz. They are given again tick by tick. An answer shifts and turns into the nearest right grasp with which the goal can be reached, closes without
a wait and carries on to the goal.
"""
import argparse
import json
import math
from pathlib import Path
import types

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

import elsewhere
import flowing
from hemmed_in import loosened
from hemmed_make import FAR, MANY
from hemmed_try import LADDER, MOVED, shifts
from loop_answers import FlowingPlace, apart
import new_starts
from planner_takeover import Moment, at_frames, keep_correction
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.pile_state import load_pile
from so101.policy_trial import PolicyTrial, next_frame_tick
from stand_mass import switches
from turned_near_piece import closing_way, fitting

turning = side.turning
ROLLS = math.radians(100)  # The wrist rolls farther only if no step has a grasp with less.


class LadderPlace(FlowingPlace):
    """For a hemmed-in piece: the nearest grasp of the first step of the ladder that has one not tried yet, at most two of a step."""

    level, taken = LADDER[0], ()

    def by_steps(self, choose, skip):
        why, roll, wide = planner.NoPlan('no step'), self.recorder.request[4], None
        for level in LADDER:
            if self.taken.count(json.dumps(level)) >= 2:
                continue
            passed = list(skip)
            for _ in range(6):  # A grasp for which the wrist would roll far may have a like one, with less to turn, right after it or on the next step.
                try:
                    with loosened(self, **limits_of(level)):
                        plan = choose(passed)
                except planner.NoPlan as error:
                    why = error
                    break
                if abs(plan['at'][4] - roll) <= ROLLS:
                    self.level = level
                    return plan
                if wide is None:
                    wide = level, plan
                passed.append(plan['pose'])
        if wide is None:
            raise why
        self.level, plan = wide
        return plan

    def choose(self, skip=()):
        return self.by_steps(super().choose, skip)

    def choose_recorded(self, skip=()):
        return self.by_steps(super().choose_recorded, skip)


class LadderGrasp(LadderPlace, flowing.Flowing):
    fit, finish = grasping.Continuation.fit, grasping.Continuation.finish


class OutOf:
    """For a hand with a finger in, or its jaws round, another piece: opens wide at once, rises straight until it is clear of every rim, and only then goes for the told piece. Put it before a Ladder class."""

    OPENS_S, RISES_MM_S, CLEAR, HIGHEST, ROUND, TIPS = .25, 120., .004, .16, .045, .007  # Metres: how far round the hand a rim counts; how far the fingertips reach below the hand point.

    def let_go(self, height):
        recorder, arm, demo = self.recorder, self.arm, self.demo
        recorder.phase = 'back up'
        here = np.asarray(grasping.demo_joints(demo), float)
        wide, first = max(here[5], arm.opened), recorder.request.copy()
        poses = np.asarray(demo.world.poses(), float)
        clouds = planner.Scene(demo.scene.parts, poses, demo.scene.walls).clouds
        tree, hand = grasping.cKDTree(np.vstack(clouds)), arm.site(here)
        touched = {int(body) - 1 for _, body, *_ in demo.world.current_arm_contacts()}
        beside = [cloud[np.linalg.norm(cloud[:, :2] - hand[:2], axis=1) < self.ROUND] for i, cloud in enumerate(clouds) if i != demo.target or i in touched]
        rim = max([float(cloud[:, 2].max()) for cloud in beside if len(cloud)], default=planner.TABLE_Z)  # Whatever stands round the fingers.
        up = None
        for rise in np.arange(.01, self.HIGHEST, .01):  # The lowest with the fingertips over the rim, and from which nothing is touched with the jaws open.
            if hand[2] + rise < rim + self.TIPS + self.CLEAR:
                continue
            q = grasping.move_hand(arm, here, (0., 0., rise))
            if q is None:
                break
            if not arm.hits(np.r_[q, wide], tree):
                up = q, rise
                break
        if up is None:
            raise planner.NoPlan('no height is clear')
        self.rose_mm = up[1] * 1e3
        opens = flowing.course(self.OPENS_S)
        begins = round(.6 * self.OPENS_S / DT)  # It starts to rise as the jaws let go.
        ways = [here[:5]]
        for part in np.linspace(0, 1, 9)[1:]:
            q = grasping.move_hand(arm, here, (0., 0., up[1] * part))
            ways.append(up[0] if part == 1 or q is None else q)
        rises = flowing.course(max(.25, up[1] * 1e3 / self.RISES_MM_S), .1, .1)
        for tick in range(begins + len(rises)):
            jaw = first[5] + (wide - first[5]) * (opens[tick] if tick < len(opens) else 1.)
            share = 0. if tick < begins else rises[tick - begins]
            arms = np.array([np.interp(share * 8, np.arange(9), column) for column in np.array(ways).T])
            blend = min(1., (tick + 1) / begins)
            recorder.request = np.r_[first[:5] * (1 - blend) + arms * blend if tick < begins else arms, jaw]
            recorder.tick()
        self.speed = np.zeros(6)

    def choose(self, skip=()):
        near = grasping.low_beside(self.arm.site(grasping.demo_joints(self.demo)), self.demo.points(), self.straight_from)
        return super().choose(skip) if near else self.choose_recorded(skip)


class OutPlace(OutOf, LadderPlace):
    pass


class OutGrasp(OutOf, LadderGrasp):
    pass


def limits_of(level):
    return {key: tuple(value) if isinstance(value, list) else value for key, value in level.items()}


def right_at(arm, scene, target, hand, start, level):
    with loosened(types.SimpleNamespace(arm=arm), **limits_of(level)):
        return fitting(arm, scene, target, hand, start)


def moved_others(going, wrong):
    """As ``shifts``: millimetres that the other pieces ended up from where they were, largest first, without those the hand held wrongly, which fall back as it lets go."""
    demo, rows = going.demo, going.recorder.observations[going.seen - 1:]
    first, last = (np.asarray(rows[k][4], float) for k in (0, -1))
    return np.sort([float(np.linalg.norm(last[i, :3] - first[i, :3])) * 1e3 for i in range(len(first)) if i != demo.target and i not in wrong])[::-1]


def answers(arm, moment, slot, hand, place, most, out=False):
    """``(tries, going)``: until one works and keeps the others where they are, or ``most`` tries. ``out``: the hand is in or around another piece."""
    tries, skip, taken = [], [], []
    going = None
    for _ in range(most):
        trial = slot.begin(moment)
        wrong = {int(body) - 1 for _, body, *_ in trial.demo.world.current_arm_contacts()} - {trial.demo.target}
        going = ((OutPlace if place else OutGrasp) if out else (LadderPlace if place else LadderGrasp))(trial, hand)
        going.taken = tuple(taken)
        near = grasping.low_beside(arm.site(grasping.demo_joints(trial.demo)), trial.demo.points(), going.straight_from)
        report = going.run('back up' if out else 'straight' if near else 'as recorded', skip, height=.03 if out else None)
        report['hemmed'] = going.level
        if out:
            report.update(rose_mm=getattr(going, 'rose_mm', None), wrong=sorted(wrong))
        tries.append(report)
        if report.get('no_plan') and 'grasp' not in report:
            break
        end = moved_others(going, wrong if out else set())
        report['shift_mm'] = dict(largest=end[:5].round(1).tolist(), moved=int((end > MOVED * 1e3).sum())) if len(end) else dict(largest=[0.], moved=0)
        if report['success'] and (report['shift_mm']['largest'][0] > FAR or report['shift_mm']['moved'] > MANY):
            report.update(success=False, why='moves the others too much')
        if report['success']:
            break
        taken.append(json.dumps(going.level))
        skip.append(np.asarray(report['grasp'], float))
    return tries, going


class Repeated(PolicyTrial):
    """The run from its first tick, moved by its own orders."""

    def __init__(self, arm, pile, play, motion, exact=True):
        ended = play['ended']
        self.own_build, self.command, self.goal = True, ended['command'], None if ended['goal'] is None else np.asarray(ended['goal'], float)
        scene = planner.Scene(pile.part_bytes, motion['body_poses_xyz_wxyz'][0].astype(float), [])
        self.start(Demonstration(elsewhere.posed(arm, motion['tick_joint_positions_rad'][0]), scene, ended['command'], ended['target'], {} if self.goal is None else dict(goal=self.goal), saved=exact), np.asarray(arm.world.arm_limits(), float))
        self.demo.arm, self.motion, self.off, self.moved = arm, motion, 0., 0.
        self.began = False

    def go_to(self, tick):
        recorder, motion = self.demo.recorder, self.motion
        for now in range(len(recorder.requested), tick):
            if not self.began and now == round(motion['begins'] * DT / DT):
                self.begin(60.)
                self.began = True
            self._tick(motion['requested_joint_targets_rad'][now].astype(float))
        self.off = float(np.abs(np.asarray(recorder.q[-1], float) - motion['tick_joint_positions_rad'][tick]).max())
        frame = min(len(motion['time_s']) - 1, int(np.searchsorted(motion['time_s'], tick * DT - 1e-6)))
        self.moved = float(np.abs(np.asarray(self.demo.world.poses(), float)[:, :3] - motion['body_poses_xyz_wxyz'][frame][:, :3]).max()) if abs(motion['time_s'][frame] - tick * DT) < 1e-6 else math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('play', type=Path)
    parser.add_argument('out')
    parser.add_argument('--at', type=float, nargs='*', default=[])
    parser.add_argument('--tries', type=int, default=6)
    parser.add_argument('--rough', action='store_true', help='the start may differ in the last bit; looking for the exact one takes forever in a run whose pieces were moved by the page')
    parser.add_argument('--out-of', type=lambda word: word == 'yes', help='yes or no; by itself: whether the hand touches another piece than the told one')
    args = parser.parse_args()
    arm, play = new_starts.begin(args.data), json.loads((args.play / 'play.json').read_text())
    arm.slanted = play['ended']['command'] == 'place'
    demo_recorder.ATTEMPT_LIMIT = 400.
    with np.load(args.play / 'motion.npz') as file:
        motion = {key: file[key] for key in file.files}
    motion['begins'] = round(motion['time_s'][play['first']] / DT)
    pile, target = load_pile(args.data / 'piles' / play['pile']), play['ended']['target']
    trial, name = Repeated(arm, pile, play, motion, not args.rough), f"{play['pile']}-play-{play['play']}"
    if args.out == 'check':
        for second in range(0, int(motion['time_s'][-1]) + 1):
            k = int(np.searchsorted(motion['time_s'], second))
            trial.go_to(round(motion['time_s'][k] / DT))
            joints = motion['tick_joint_positions_rad'][round(motion['time_s'][k] / DT)].astype(float)
            piece, hand = motion['body_poses_xyz_wxyz'][k][target].astype(float), arm.site(joints)
            scene = planner.Scene(pile.part_bytes, motion['body_poses_xyz_wxyz'][k].astype(float), [])
            near = np.linalg.norm(scene.clouds[target] - hand[:3], axis=1).min()
            fits = fitting(arm, scene, target, hand, joints) if near < .12 else []
            touched = sorted({int(body) - 1 for _, body, *_ in trial.demo.world.current_arm_contacts()})
            print(f"{motion['time_s'][k]:5.2f} s | off {trial.off:.1e} rad, pieces {trial.moved * 1e3:.3f} mm | hand to piece {near * 1e3:4.0f} mm, jaws {joints[5]:+.2f} told {motion['requested_joint_targets_rad'][min(15249, round(motion['time_s'][k] / DT))][5]:+.2f} | "
                  f"piece moved {np.linalg.norm(piece[:3] - motion['body_poses_xyz_wxyz'][0][target][:3]) * 1e3:.1f} mm, touches {touched} | right grasps {len(fits)}" + (' nearest %.0f mm %.0f deg' % (lambda a: (a[0] * 1e3, a[1]))(apart(hand, fits)) if fits else ''), flush=True)
        return
    out, rows = Path(args.out), []
    out.mkdir(parents=True, exist_ok=True)
    doc = dict(pile_id=play['pile'], pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(play['pile'].split('_')[1]), command=dict(phrase=play['ended']['command'], target_index=target, goal_xy=play['ended']['goal']), static_boxes=[], placement=None)
    for second in sorted(args.at):
        k = int(np.searchsorted(motion['time_s'], second + 1e-6)) - 1
        tick = round(motion['time_s'][k] / DT)
        trial.go_to(tick)
        start = np.asarray(trial.demo.recorder.q[-1], float)
        scene = planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), [])
        hand, moment, slot = arm.site(start), Moment(trial), Slot()
        row = dict(second=second, tick=tick, off_rad=trial.off, touches=sorted({int(body) - 1 for _, body, *_ in trial.demo.world.current_arm_contacts()}))
        rows.append(row)
        stuck = bool(set(row['touches']) - {target}) if args.out_of is None else args.out_of
        tries, going = answers(arm, moment, slot, hand, play['ended']['command'] == 'place', args.tries, stuck)
        row.update(out=stuck, rose_mm=tries[-1].get('rose_mm') if tries else None)
        row['tries'] = [(report['kind'], json.dumps(report['hemmed'])[:34], report['success'], report.get('why'), report.get('shift_mm')) for report in tries]
        row['result'] = 'works' if tries and tries[-1]['success'] else 'planner fails'
        if row['result'] == 'works':
            fits = right_at(arm, scene, target, hand, start, going.level)
            away, turn = apart(hand, fits) if fits else (math.nan, math.nan)
            chosen = np.asarray(tries[-1]['grasp'], float)
            off = hand[:3] - chosen[:3]
            row.update(level=going.level, fits=len(fits), off=dict(beside_mm=round(float(np.linalg.norm(off[:2])) * 1e3, 1), high_mm=round(float(off[2]) * 1e3, 1), roll_deg=round(math.degrees(tries[-1]['grasp_joints'][4] - start[4]), 1),
                                                                   away_mm=round(away * 1e3, 1), turn_deg=round(turn, 1)), near_switch=bool(fits) and switches(arm, start, fits))
            label = f'{name}-{second:g}'
            extra = dict(state_repeats=True, attempt=label, source_state='play', made=f"own {play['ended']['command']}, stands free", same_state=dict(id=label), play_moment="Matt's run: wrong piece in the jaws" if stuck else "Matt's run", play_success=False,
                         side=dict(id=label, place="Matt's run", way='stand', off=row['off'], source=play['play'], piece=int(target), own=None), flow='arrived', near_switch=row['near_switch'], moment='hovering', hemmed=dict(limits=going.level, firm=False, shift_mm=tries[-1]['shift_mm'], held=None), asked_for='Matt, 31 Dec 16:26Z: make some training data based on that run',
                         right_grasps=[[*np.round(np.r_[site, quat], 5).tolist(), round(math.degrees(way), 1)] for site, quat, way in fits])
            row['saved'] = keep_correction(types.SimpleNamespace(data=args.data, corrections=out), dict(name=label, recording=play['recording'], late=None, weights=dict(name=play['weights'])), types.SimpleNamespace(doc=doc),
                                           dict(decision=0, tick=tick, tries=tries, kind=tries[-1]['kind']), going, at_frames(motion['requested_joint_targets_rad'].astype(float), tick, 50), int(motion['begins']), None, extra)
        print(row, flush=True)
    (out / 'answers.json').write_text(json.dumps(rows, default=float, indent=1))


if __name__ == '__main__':
    main()
