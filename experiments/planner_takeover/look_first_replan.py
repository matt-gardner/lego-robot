"""Ordinary grasps done again as "look first, then turn". An experiment; replaces nothing.

usage: look_first_replan.py DATA OUT --whole LIST --own-only [--processes 5]      as continue_commands.py, whose checks and files it uses
       look_first_replan.py DATA OUT --check                                      the table of what came out, and whether anything moved for what was not seen yet

1. Look   From the start the hand goes to HIGH over the table, wrist roll as it is, to where the told piece would be in the middle of the wrist picture if it lay at the told point. That point is 0 to 8 mm off, like a
          simulated table view, always the same height over the table. The way is made by ``look_way`` from the joints, the told point and the height alone.
2. Seen   At every camera frame: is the piece SEEN, that is at least 90% of its outline inside the picture, half of that visible, and at least 150 pixels of 320x240? From that frame on the lie is known.
3. Turn   At once, without stopping: the planner's usual choice of grasp, the least turn from where the hand is now, through a point 30 mm over the grasp (else 40, 50, 20), turned by then, and on down in one motion.
Not seen at the end of the first way: a second look, SECOND high and towards the middle of what is visible of the piece, or over the same point if nothing is. At most two of those. These are the kind "look twice".
If the way to look is blocked the start is left out: going round something that was not seen would tell of it.

PASS MARKS, written before the first run:
- at least 17 of 20 random starts give a recording that the recorder accepts;
- 0 starts whose motion before SEEN differs from ``look_way``'s (nothing but joints, told point and height goes in), and the wrist roll moves under 1 degree before SEEN;
- middle added time from the start of the approach to the closing at most 1.0 s;
- less smooth than the old recording by the pilot's rules (pilot_table.py) in at most 2 of 20;
- clearly worse by eye in at most 1 of 20 pairs.
Told apart from the pass marks: starts at which look_first.py found no pose that shows the piece from 70 mm. They only say what the second look is worth.

SECOND TEST, written after the first (17 of 20; all 3 failures: way to the look at 70 mm blocked by the pile, free at 85 mm) and before its own run: LOOK_HIGH_MM=85 for EVERY start, not only where the pile
is in the way, as that would tell of what was not seen. On 40 starts that were not used before; the 5 blocked ones again, told apart, as 85 mm was chosen on them.
- at least 36 of the 40 give a recording; nothing moves for what was not seen, as above; middle added time at most 1.0 s; less smooth in at most 10% of the pairs.

THIRD TEST, written before it ran: ``turning_way``, as in long turns the hand swung past the piece and came back. 40 other starts, the limits of the second test. Tried out on starts that were used before.
"""
import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import continue_commands as commands  # First: sets thread counts before numpy.
import numpy as np

from in_picture import SOME, TARGET, View, is_in
from look_first import with_roll
from so101 import arm_planner as planner
from so101 import command_continuation, demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT

HIGH, SECOND, LOOKS = float(os.environ.get('LOOK_HIGH_MM', 85)) / 1e3, .085, 3  # From the environment, so that the workers have it too.
LOWER = .06  # Height of the second look at a piece that is in full view but too small.
OFF_MM, PIECE_UP = 8., .01  # The told point: greatest error, and its height over the table, whatever the piece.
PIXELS = 4 * 150  # In the 640x480 picture.
OVER = .03, .04, .05, .02
BACK, SIDE = np.arange(-.02, .101, .005), (-.02, -.01, 0., .01, .02)
SHORTEST, FEWEST_S = .5, 3  # Seconds of the turning leg at least; grasps tried.
WAITS, EARLIER = .3, .25  # Seconds that a turn must last longer than the way for the arm to go ahead of it; seconds before the end of the turn at which the hand begins to go down.


def look_pose(arm, aim, height, joints):
    """Joints with the wrist roll and jaws of ``joints`` that hold ``aim`` in the middle of the wrist picture from ``height``."""
    out = np.array([*aim[:2] / np.linalg.norm(aim[:2]), 0.])
    left, fovy, found = np.array([-out[1], out[0], 0.]), planner.camera_fovy(arm), []
    for back in BACK:
        for side in SIDE:
            q = with_roll(arm, np.r_[(aim - out * back + left * side)[:2], planner.TABLE_Z + height], joints[4], joints)
            if q is None:
                continue
            q = np.r_[q[:4], joints[4], joints[5]]
            seen = planner.image_position(arm.site(q, 'wrist_cam'), aim, fovy)
            if seen:
                found.append((math.hypot(seen[0] - .5, (seen[1] - .5) * .75), q))
    best = min(found, key=lambda pose: pose[0], default=None)
    return best[1] if best and best[0] < 1 / 6 else None


def look_way(arm, joints, speed, aim, height, limits):
    """The way to look. All that goes in is known before the piece is seen."""
    joints, end = np.asarray(joints, float), look_pose(arm, np.asarray(aim, float), height, np.asarray(joints, float))
    if end is None:
        return None
    far = max(np.abs(end - joints)[:5].max() / grasping.APPROACH[1], np.linalg.norm(arm.site(end)[:3] - arm.site(joints)[:3]) / grasping.APPROACH[2])
    seconds = max(SHORTEST, grasping.APPROACH[0] * math.sqrt(min(1., far)))
    return np.clip(grasping.smooth_way([joints, end], speed, [seconds]), limits[:, 0], limits[:, 1])


class Eye(View):
    def middle(self, q, poses):
        """Where the middle of the visible part of the piece lies, taken to be ``PIECE_UP`` over the table. After ``look``, which sets the scene."""
        self.look(q, poses)
        mine = self.rays[self.cast(self.rays, [0, 0, 0, 0, 0, 1]) >= 0]
        if not len(mine):
            return None
        first = self.cast(mine, SOME)
        mine = mine[self.model.geom_group[first] == TARGET]
        if not len(mine):
            return None
        turn, origin = self.data.cam_xmat[self.camera].reshape(3, 3), self.data.cam_xpos[self.camera]
        ray = turn @ mine.mean(0)
        return None if ray[2] > -.1 else origin + ray * (planner.TABLE_Z + PIECE_UP - origin[2]) / ray[2]


def enough(at):
    return is_in(at) and at['visible'] >= PIXELS


class LookFirst(grasping.Continuation):
    def __init__(self, trial, told, eye):
        super().__init__(trial, trial.demo.arm.site(trial.demo.world.joints()))
        self.told, self.eye, self.story = np.asarray(told, float), eye, dict(looks=[])

    def free(self, obstacles, way, touch=False):
        arm = self.arm
        here = arm.site(way[0])[:3]
        return not any(arm.hits(q, obstacles.others, touch=bool(touch or np.linalg.norm(arm.site(q)[:3] - here) < grasping.SOFT)) or arm.hits(q, obstacles.own, touch=True)
                       for q in way[::max(1, min(25, len(way) // 12))]) and arm.camera_clear(way[::50], obstacles.others) and arm.passes_itself(way[::25])

    def now(self):
        """What the camera has: the piece at the newest frame."""
        _, _, q, _, poses = self.recorder.observations[-1]
        return self.eye.look(np.asarray(q, float), np.asarray(poses, float))

    def moving(self):
        frame = round(1 / 30 / DT)
        told = np.asarray(self.recorder.requested[-frame - 1:], float)
        return (told[-1] - told[0]) / ((len(told) - 1) * DT)

    def look_until_seen(self, obstacles):
        recorder, aim, height = self.recorder, self.told, HIGH
        for number in range(LOOKS):
            begin, joints = len(recorder.requested), recorder.request.copy()
            speed = np.zeros(6)
            way = look_way(self.arm, joints, speed, aim, height, self.trial.limits)
            self.story['looks'].append(dict(tick=begin, joints=joints.tolist(), aim=np.asarray(aim).tolist(), height=height))
            if way is None:
                raise planner.NoPlan(f'look {number + 1}: out of reach')
            if not self.free(obstacles, way):
                raise planner.NoPlan(f'look {number + 1}: way not free')
            for order in way:
                recorder.request, frames = order, len(recorder.observations)
                recorder.tick()
                if len(recorder.observations) > frames and enough(at := self.now()):
                    self.story.update(seen_tick=len(recorder.requested), seen_frame=len(recorder.observations) - 1, look_height_mm=height * 1e3, seen=at, number=number + 1)
                    return
            _, _, q, _, poses = recorder.observations[-1]
            last = self.now()
            small = is_in(last)  # All there and open to view, only too few pixels: nearer. Otherwise it is cut off or covered.
            middle = self.eye.middle(np.asarray(q, float), np.asarray(poses, float))
            aim, height = aim if middle is None else middle, LOWER if small else SECOND
        raise planner.NoPlan('never seen well enough')

    def turning_way(self, joints, above, end, speed, over):
        """``(way, ticks of its first part)`` from ``joints`` at ``speed`` over ``above`` to ``end``.

        The arm takes the time of its own way and only the wrist roll that of its turn. If all took the longest time, a hand that is fast when it sees the piece would coast past it during a long turn.
        """
        arm, limits = self.arm, self.trial.limits
        move = np.linalg.norm(arm.site(above)[:3] - arm.site(joints)[:3])
        turn = max(SHORTEST, grasping.leg_seconds(abs(above[4] - joints[4]), 0., last=False))
        carry = max(SHORTEST, grasping.leg_seconds(np.abs(above - joints)[:4].max(), move, last=False))
        down = grasping.DESCENT[0] * over / grasping.DESCENT[2]
        if turn - carry < WAITS:
            first = max(turn, carry)
            way = grasping.smooth_way([joints, above, end], speed, [first, down])
        else:
            first = turn - EARLIER  # By then all but a hundredth of the turn is done.
            stays = max(0, round(first / DT) - round(carry / DT))
            way = np.vstack([grasping.smooth_way([joints, above], speed, [carry]), np.repeat(above[None], stays, 0), grasping.smooth_way([above, end], np.zeros(6), [down])])
            roll = np.concatenate([grasping.smooth_way([joints[4:5], above[4:5]], speed[4:5], [turn])[:, 0], np.full(len(way), above[4])])[:len(way)]
            after = round(turn / DT)
            way[:, 4] = roll
            if after < len(way):  # The little that the roll still changes on the way down.
                way[after:, 4] = grasping.smooth_way([above[4:5], end[4:5]], np.zeros(1), [(len(way) - after) * DT])[:len(way) - after, 0]
        return np.clip(way, limits[:, 0], limits[:, 1]), round(first / DT)

    def choose_recorded(self, skip=()):
        """Looks, and then chooses for what is seen: the hand moves in here."""
        obstacles = grasping.Obstacles(self.demo.scene, self.demo.target)
        self.look_until_seen(obstacles)
        return self.choose_seen(obstacles, skip)

    def choose_seen(self, obstacles, skip):
        arm, demo = self.arm, self.demo
        joints, speed = self.recorder.request.copy(), self.moving()
        here = arm.site(joints)
        seed, options = grasping.recorded_grasps(arm, demo.scene, demo.target, here)
        why, fitting = 'no graspable sides', 0
        for option in options:
            pose = np.r_[option[1], grasping.quaternion(option[2])]
            if any(np.linalg.norm(pose[:3] - old[:3]) < grasping.APART[0] * len(skip) and grasping.turn_between(pose[3:], np.asarray(old)[3:]) < grasping.APART[1] * len(skip) for old in skip):
                continue
            grasp = self.fit(obstacles, option, seed, as_recorded=True)
            if grasp is None:
                why = 'no room for the hand' if why.startswith('no g') else why
                continue
            end, why, fitting = np.r_[grasp['at'], grasp['opened']], 'no free way to a grasp', fitting + 1
            for over in OVER:
                above = arm.ik(grasp['site'] + grasp['up'] * over, grasp['heading'], end, grasp['pitch'])
                if above is None:
                    continue
                above = np.r_[above, grasp['opened']]
                way, part = self.turning_way(joints, above, end, speed, over)
                if self.free(obstacles, way[:part]) and self.free(obstacles, way[part:], True) and arm.reaches([above, end]):
                    return dict(grasp, cost=option[0], pose=pose, way=way, first_part=part, bend=over)
            if fitting == 40:
                break
        raise planner.NoPlan(why)


def told_point(name, scene, target):
    rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16))
    way, far = rng.uniform(0, 2 * math.pi), rng.uniform(0, OFF_MM) / 1e3
    return np.r_[scene.centre(target)[:2] + far * np.array([math.cos(way), math.sin(way)]), planner.TABLE_Z + PIECE_UP], far * 1e3


MACHINE = 'FileNotFoundError', 'OSError', 'BlockingIOError', 'PermissionError', 'process died'  # Errors that say nothing about the grasp.


def patient(function, tries=20, wait=3.):
    """``function``, again while the shared folder is away, as when the host sleeps."""
    def again(*args, **more):
        for left in range(tries - 1, -1, -1):
            try:
                return function(*args, **more)
            except OSError:
                if not left:
                    raise
                time.sleep(wait)
    return again


def of_machine(path):
    return json.loads(path.read_text()).get('error', '').startswith(MACHINE)


def with_engine(load):
    """Old recordings do not say in which engine they were made. That only matters for playing them again; here only their pile, start and task are used."""
    def loaded(*args, **more):
        found = load(*args, **more)
        found.doc.setdefault('engine', dict(native_sha256='not recorded', settings={}))
        found.doc.setdefault('placement', None)
        return found
    return loaded


def own_work(job):
    # Limits count the processor's time: the clock goes on while the host sleeps or others take the processor.
    demo_recorder.time = types.SimpleNamespace(perf_counter=time.process_time)
    commands.time = types.SimpleNamespace(time=time.process_time, strftime=time.strftime, sleep=time.sleep)
    commands.write_result = patient(commands.write_result)
    data = job[0].data
    commands.load_trajectory = with_engine(patient(functools.partial(commands.load_trajectory, piles=data / 'piles', robots=data / 'robot')))  # Corrections have no piles beside them.
    name, eye = job[1], []

    def goings(command, begin, **_):
        skip = []
        for _ in range(FEWEST_S):
            trial = begin()
            demo = trial.demo
            eye[:] = eye or [Eye(demo.arm, demo.scene, demo.target)]
            told, off = told_point('/'.join(name.split('/')[-2:]), demo.scene, demo.target)  # A start may be named by its whole path, as corrections are.
            going = LookFirst(trial, told, eye[0])
            report = going.run('as recorded', skip)
            report.update(kind='look twice' if len(going.story['looks']) > 1 else 'look first', look=going.story, told_off_mm=off)
            yield report, going
            if report['success'] or report.get('no_plan'):
                return
            skip.append(np.asarray(report['grasp'], float))
    command_continuation.goings = goings
    return commands.work(job)


def check(data, out):
    """Says for every start what came out, and makes the way before SEEN again from what was known."""
    from so101.trajectory_data import load_trajectory
    demo_recorder.engine(wheels=data / 'engine')
    arm, rows = planner.Arm(str(data / 'robot' / commands.ROBOT)), []
    limits = np.asarray(arm.world.arm_limits(), float)
    for path in sorted((out / 'states').glob('*.json')):
        result = json.loads(path.read_text())
        name = result.get('name') or result['states'][0]['recording']
        found = [row for state in result['states'] for row in state.get('rows', ())]
        if not found or not found[0].get('saved'):
            why = str(result.get('error')) if not found else str(found[0].get('left_out') or found[0]['why'])
            rows.append(dict(name=name, why=why, tries=[t.get('why') for t in found[0]['tries']] if found else []))
            continue
        new, old = load_trajectory(Path(found[0]['saved']), piles=data / 'piles', robots=data / 'robot'), load_trajectory(data / 'trajectories' / name, piles=data / 'piles', robots=data / 'robot')
        report = found[0]['tries'][-1]
        told, seen = new['requested_joint_targets_rad'].astype(float), report['look']['seen_tick']
        apart = []
        for look, after in zip(report['look']['looks'], [*(l['tick'] for l in report['look']['looks'][1:]), seen]):
            way = look_way(arm, look['joints'], np.zeros(6), look['aim'], look['height'], limits)
            apart.append(float(np.abs(way[:after - look['tick']] - told[look['tick']:after]).max()))
        phases, begin = new['tick_phase'], new.doc['correction']['decision_tick']
        joints, close = new['tick_joint_positions_rad'].astype(float), begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
        roll = np.degrees(joints[begin:close + 1, 4])
        old_begin, old_close = (int(np.flatnonzero(old['tick_phase'] == phase)[0]) for phase in ('approach', 'close'))
        old_roll = np.degrees(old['requested_joint_targets_rad'][[old_begin, old_close], 4].astype(float))  # The orders, as old recordings have no joints at every tick.
        hand = arm.site(joints[seen])
        rows.append(dict(name=name, saved=found[0]['saved'], kind=report['kind'], tries=len(found[0]['tries']), apart=max(apart), roll_before=float(np.ptp(roll[:seen - begin + 1])), turn=float(roll[-1] - roll[0]),
                         turn_after=float(roll[-1] - roll[seen - begin]), old_turn=float(old_roll[1] - old_roll[0]), seen_s=(seen - begin) * DT, closes_s=(close - begin) * DT, old_s=(old_close - old_begin) * DT,
                         high=float((hand[2] - planner.TABLE_Z) * 1e3), pixels=report['look']['seen']['visible'] / 4, told_off=report['told_off_mm'], behind=report['behind_deg'], opened_mm=report['bend_mm']))
    good = [row for row in rows if 'saved' in row]
    print(f'{len(rows)} starts, {len(good)} recordings;', {kind: sum(row['kind'] == kind for row in good) for kind in ('look first', 'look twice')}, '; more than one try:', sum(row['tries'] > 1 for row in good))
    for row in rows:
        if 'saved' not in row:
            print('  none:', row['name'], row['why'], row['tries'])
    q = lambda values: np.percentile(values, [0, 25, 50, 75, 100]).round(2).tolist()
    if good:
        print('motion before SEEN against the way made again from joints, told point and height: greatest difference', max(row['apart'] for row in good), 'rad; differ:', sum(row['apart'] > 1e-6 for row in good))
        print('wrist roll before SEEN, deg:', q([row['roll_before'] for row in good]), ' 1 or more:', sum(row['roll_before'] >= 1 for row in good))
        some = [row for row in good if abs(row['turn']) >= 15]
        print(f'share of the turn after SEEN ({len(some)} that turn 15 deg or more):', q([row['turn_after'] / row['turn'] for row in some] or [0]), ' turn, deg: new', q([abs(row['turn']) for row in good]), 'old', q([abs(row['old_turn']) for row in good]))
        for key, words in (('seen_s', 'seen after, s'), ('closes_s', 'closes after, s'), ('old_s', 'old closes after, s'), ('high', 'hand high when seen, mm'), ('pixels', 'pixels when seen'), ('behind', 'behind its orders, deg')):
            print(f'{words}:', q([row[key] for row in good]))
        print('ADDED TIME, s:', q([row['closes_s'] - row['old_s'] for row in good]))
    (out.parent / 'check.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    if '--check' in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument('data', type=Path)
        parser.add_argument('out', type=Path)
        parser.add_argument('--check', action='store_true')
        args = parser.parse_args()
        check(args.data, args.out)
    else:
        in_own_process = commands.in_own_process
        commands.in_own_process = lambda job: in_own_process(job, own_work)
        commands.write_result = patient(commands.write_result)
        for path in (Path(sys.argv[2]) / 'states').glob('*.json'):  # What the machine spoiled is done again.
            if of_machine(path):
                path.unlink()
        commands.main()
