"""Corrections for hands that are displaced from a right grasp, or stand blocked on something. In piles of the training data, on any piece that the planner can grasp.

usage: displaced_hands.py jobs DATA HEAPS.json JOBS.json --part A|B|C --pieces LOW HIGH --count N [--per-pile 3] [--seed 1]
       displaced_hands.py run DATA OUT JOBS.json [--processes 9] [--limit FILE] [--first N]                      goes on where it stopped; checks and files of continue_commands.py
       displaced_hands.py table OUT

The arm goes from home to above the piece and down to a place beside or over a right grasp, the one that recordings would choose. Then the planner answers from there.
Drawn independently, so that none tells the answer: the offset; how the hand came (standing 60%, order run ahead 20%, arriving at 20 to 40 mm/s 20%); how long it stands (0.3 to 2 s); jaws up to 15 degrees wider.
A   side 20% (5 to 20 mm sideways, 0 to 2 mm high), high 34% (4 to 10 mm high, 0 to 2 mm sideways, turned at most 3 degrees), both 26%, right 20% (0 to 1.5 mm, 0 to 1 mm, 0 to 2 degrees: only closing is missing);
    half of side and both are turned 15 to 40 degrees, the others 0 to 3
B   high 75%, right 25%, never turned
D   25 to 70 mm over the grasp, 0 to 15 mm sideways, the wrist right already (0 to 3 degrees): in view, but nothing to turn. Only made if asked for
E   20 to 50 mm beside the grasp and 15 to 50 mm over it, the hand leaning up to 6 degrees more or less; half turned 5 to 40 degrees, half 0 to 3; jaws shut 35%; the middle of the piece in view 50%, at the picture's edge 30%, just outside 20%;
    30% only on pieces with another one within 8 mm beside them. Where the piece is not in view, training must leave out the wrist roll until it is (frames.json of next_set_handover.py says from when)
C   the hand 3 to 6 mm off along the way the jaws close, lowered until it stands on the told piece (70%) or a neighbour (30%) with its order 4 to 8 mm deeper. The answer goes straight up until nothing is touched,
    then over the grasp, down, and closes.
Left out and counted: a start where the hand touched anything before (A, B), stands on the wrong thing (C), moved a piece by over 1.5 mm, or shows under 150 pixels of the piece (320x240); an answer of C that slides,
that is moves over 1.5 mm level before it has risen 3 mm.
"""
import argparse
from collections import Counter, defaultdict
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
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from look_first_replan import of_machine, patient, with_engine
from so101 import arm_planner as planner
from so101 import command_continuation, demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.policy_trial import PolicyTrial, next_frame_tick

KINDS = dict(A=(('side', .2), ('high', .34), ('both', .26), ('right', .2)), B=(('high', .75), ('right', .25)), D=(('above', 1.),), E=(('far', 1.),), C=(('on the piece', .48), ('on a neighbour', .52)))  # Tries: half of the first and a fifth of the second find a start, so recordings come out about 70 to 30.
COMES = ('standing', .6), ('order run ahead', .2), ('arriving', .2)
VIEWS, JAWS, CLOSE, SEEN = (('in view', .5), ('at the edge', .3), ('just outside', .2)), (('open', .65), ('shut', .35)), .3, {'in view': (600, 1e9), 'at the edge': (160, 1e9), 'just outside': (0, 160)}  # SEEN: pixels of 640x480.
TURNED, JAW, PIXELS, REACH = .5, 15., 600, (.10, .33)
OVER, TRIES, PIECES, MOVED = .04, 16, 30, .0015
RISES, CLEAR, SLIDES = (.007, .010, .014, .020), .003, .0015  # The hand stays 2 mm lower than ordered.


def draw(rng, pairs):
    names, shares = zip(*pairs)
    return str(rng.choice(names, p=shares))


def right_grasp(arm, scene, target, home, limits):
    """The grasp that recordings would choose, with a free way from home, or None."""
    obstacles, toward = grasping.Obstacles(scene, target), arm.site(home)
    seed, options = grasping.recorded_grasps(arm, scene, target, toward)
    fitting = 0
    for option in options:
        grasp = grasping.fit(arm, obstacles, option, seed, True)
        if grasp is None:
            continue
        fitting += 1
        if grasping.recorded_way(arm, obstacles, grasp, home, np.zeros(6), limits):
            return grasp, obstacles
        if fitting == 6:
            break
    return None


def view_of(arm, joints, middle):
    """Where the middle of the piece lies in the wrist picture: ``in view``, ``at the edge``, ``just outside``, or None if farther out."""
    at = planner.image_position(arm.site(joints, 'wrist_cam'), middle, planner.camera_fovy(arm))
    out = math.inf if at is None else max(-at[0], at[0] - 1, -at[1], at[1] - 1)  # Of the picture's width or height; negative inside.
    return 'in view' if out < -.15 else 'at the edge' if out < .1 else 'just outside' if out < .6 else None


def close_neighbour(scene, target):
    """Whether another piece lies within 8 mm of this one, beside it and not only under or over it."""
    own, others = scene.clouds[target], scene.others(target)
    others = others[(others[:, 2] > own[:, 2].min() + .003) & (others[:, 2] < own[:, 2].max() + .02)]
    return bool(len(others) and cKDTree(others).query(own)[0].min() < .008)


class Start:
    """Finds a place for the hand and brings it there."""

    def __init__(self, arm, trial, job, rng):
        self.arm, self.trial, self.job, self.rng, self.recorder = arm, trial, job, rng, trial.demo.recorder

    def offset(self, grasp):
        """Metres from the grasp in the world, and radians of turn."""
        rng, kind = self.rng, self.job['kind']
        if self.job['part'] == 'C':
            across = planner.rotation([math.cos(grasp['heading'] / 2), 0., 0., math.sin(grasp['heading'] / 2)])  # Its x axis is the way the jaws close.
            level = across[:, 0] * rng.uniform(3, 6) * rng.choice((-1, 1)) + across[:, 1] * rng.uniform(-2.5, 2.5)
            return np.array([level[0], level[1], 0.]) / 1e3, math.radians(rng.uniform(-10, 10))
        far = rng.uniform(5, 20) if kind in ('side', 'both') else rng.uniform(0, 1.5 if kind == 'right' else 2)
        up = rng.uniform(4, 10) if kind in ('high', 'both') else rng.uniform(0, 1 if kind == 'right' else 2)
        angle = rng.uniform(0, 2 * math.pi)
        if kind == 'above':
            far, up = rng.uniform(0, 15), rng.uniform(25, 70)
        if kind == 'far':
            far, up = rng.uniform(20, 50), rng.uniform(15, 50)
        turn = rng.uniform(5 if kind == 'far' else 15, 40) if self.job['turned'] else rng.uniform(0, 2 if kind == 'right' else 3)
        return np.array([far * math.cos(angle), far * math.sin(angle), up]) / 1e3, math.radians(turn * rng.choice((-1, 1)))

    def place(self, grasp, obstacles):
        """``(joints there, joints above, offset, turn)`` with room for the hand, or None."""
        arm, rng, at = self.arm, self.rng, np.r_[grasp['at'], grasp['opened']]
        for _ in range(TRIES * (4 if self.job['part'] in 'CE' else 1)):
            shift, turn = self.offset(grasp)
            there = grasping.move_hand(arm, at, shift)
            above = None if there is None else grasping.move_hand(arm, np.r_[there, at[5]], (0., 0., OVER))
            if above is None:
                continue
            jaw = min(at[5] + math.radians(rng.uniform(*((0, JAW) if self.job['part'] != 'C' else (-8, 3) if self.job['kind'] == 'on the piece' else (0, 12)))), arm.opened)
            there, above = np.r_[there[:4], there[4] + turn, jaw], np.r_[above[:4], above[4] + turn, jaw]
            if self.job['part'] == 'E':
                if self.job['jaws'] == 'shut':
                    there[5] = above[5] = planner.CLOSED
                leaning = there + np.r_[0., 0., 0., math.radians(rng.uniform(-6, 6)), 0., 0.]
                leaning = grasping.move_hand(arm, leaning, arm.site(there)[:3] - arm.site(leaning)[:3])
                higher = None if leaning is None else grasping.move_hand(arm, np.r_[leaning, jaw], (0., 0., OVER))
                if higher is None or view_of(arm, np.r_[leaning, jaw], self.middle) != self.job['view']:
                    continue
                there, above = np.r_[leaning[:5], there[5]], np.r_[higher[:5], above[5]]
            way = [above + (there - above) * u for u in np.linspace(0, 1, 9)]
            if not arm.passes_itself([above, there]) or not arm.camera_clear(way, obstacles.others):
                continue
            soft = [np.linalg.norm(arm.site(q)[:3] - arm.site(there)[:3]) < grasping.SOFT for q in way]
            if self.job['part'] == 'C':  # Something must be under a finger, the right thing, and nothing higher up.
                own, others = ([bool(arm.hits(q, tree, touch=True)) for q in way] for tree in (obstacles.own, obstacles.others))
                wanted, other = (own, others) if self.job['kind'] == 'on the piece' else (others, own)
                first = next((i for i, hit in enumerate(wanted) if hit), None)
                if first is None or first < 4 or any(other[:first + 1]):
                    continue
            elif any(arm.hits(q, obstacles.others, touch=bool(near)) or arm.hits(q, obstacles.own, touch=True) for q, near in zip(way, soft)):
                continue
            return there, above, shift, turn
        return None

    def ticks(self, way):
        for request in way:
            self.trial._tick(request)

    def to_frame(self, frames=0):
        frame = round(len(self.recorder.requested) * DT * 30) + frames
        while next_frame_tick(frame) < len(self.recorder.requested):
            frame += 1
        while len(self.recorder.requested) < next_frame_tick(frame):
            self.trial._tick(self.recorder.request)

    def go(self, there, above, limits):
        """Brings the hand there. Says why the start is no good, or None."""
        arm, recorder, job, rng = self.arm, self.recorder, self.job, self.rng
        if job['part'] != 'C':  # A hand that came down stays higher than its order; the place meant is where it really stands.
            lower = grasping.move_hand(arm, there, (0., 0., -SAGS))
            there = there if lower is None else np.r_[lower[:4], there[4:]]
        before, home = np.asarray(self.trial.demo.world.poses(), float), recorder.request.copy()
        far = max(np.abs(above - home)[:5].max() / grasping.APPROACH[1], np.linalg.norm(arm.site(above)[:3] - arm.site(home)[:3]) / grasping.APPROACH[2])
        self.ticks(np.clip(grasping.smooth_way([home, above], np.zeros(6), [max(.8, 2.5 * math.sqrt(min(1., far)))]), limits[:, 0], limits[:, 1]))
        clip = lambda q: np.clip(q, limits[:, 0], limits[:, 1])
        if job['part'] == 'C':
            wanted, order, since = rng.uniform(.004, .008), 0., 0
            self.ticks(clip(grasping.smooth_way([above, above + (there - above) * .45], np.zeros(6), [.7])))
            low = grasping.move_hand(arm, there, (0., 0., -.012))
            if low is None:
                return 'cannot go lower there'
            start, low = recorder.request.copy(), np.r_[low[:4], there[4:]]
            count = round((arm.site(start)[2] - arm.site(low)[2]) / .03 / DT)  # 30 mm/s.
            for i in range(count):
                self.trial._tick(clip(start + (low - start) * (i + 1) / count))
                if i % 10 == 9:
                    here = arm.site(recorder.q[-1])[2]
                    if here - arm.site(recorder.request)[2] >= wanted and abs(here - arm.site(recorder.q[-51])[2]) < .0005:
                        break
            else:
                return 'nothing held it up'
        else:
            move, speed = np.zeros(3), .06
            if job['how'] == 'order run ahead':
                way = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(.2, 1.)])
                move = way / np.linalg.norm(way) * rng.uniform(.006, .015)
            elif job['how'] == 'arriving':
                angle = rng.uniform(0, 2 * math.pi)
                way = np.array([math.cos(angle), math.sin(angle), -rng.uniform(.2, 1.)])
                move, speed = way / np.linalg.norm(way) * rng.uniform(.006, .012), rng.uniform(.02, .04)
            begin = there
            if job['how'] == 'arriving':
                back = grasping.move_hand(arm, there, -move)
                begin = there if back is None else np.r_[back[:4], there[4:]]
            self.ticks(clip(grasping.smooth_way([above, begin], np.zeros(6), [1.1])))
            goal = there if job['how'] == 'arriving' else begin
            if job['how'] == 'order run ahead':
                moved = grasping.move_hand(arm, begin, move)
                goal = begin if moved is None else np.r_[moved[:4], begin[4:]]
            if np.abs(goal - begin).max() > 1e-6:
                count = max(1, round(np.linalg.norm(move) / speed / DT))
                self.ticks(clip(begin + (goal - begin) * (np.arange(1, count + 1) / count)[:, None]))
        self.to_frame(0 if job['how'] == 'arriving' and job['part'] != 'C' else int(rng.integers(9, 60)))
        now = np.asarray(self.trial.demo.world.poses(), float)
        touched = set(grasping.arm_touches(self.trial.demo.world))
        if np.linalg.norm(now[:, :3] - before[:, :3], axis=1).max() > MOVED:
            return 'moved a piece on the way'
        if job['part'] != 'C':
            return 'touched a piece on the way' if recorder.touched_piece or touched else None
        own = self.trial.demo.target in touched
        if not touched or own != (job['kind'] == 'on the piece') or not own and not touched:
            return 'stands on something else, or on nothing'
        here, order = arm.site(recorder.q[-1]), arm.site(recorder.request)
        if here[2] - order[2] < .0035 or abs(here[2] - arm.site(recorder.q[-51])[2]) > .0005:
            return 'is not held up'
        return None


class UpFirst(grasping.Continuation):
    """Straight up until nothing is touched, then over the grasp, down and close."""

    def plans(self):
        arm, demo, here = self.arm, self.demo, np.r_[np.asarray(grasping.demo_joints(self.demo), float)[:5], self.recorder.request[5]]
        obstacles, site, looked, found, self.why = grasping.Obstacles(demo.scene, demo.target), arm.site(here), 0, [], Counter()
        for option in grasping.nearest_grasps(arm, demo.scene, demo.target, site, here):
            grasp = self.fit(obstacles, option, here)
            if grasp is None:
                self.why['does not fit'] += 1
                continue
            looked += 1
            end = np.r_[grasp['at'], grasp['opened']]
            for rise in RISES:
                up = grasping.move_hand(arm, here, (0., 0., rise))
                if up is None or arm.hits(up := np.r_[up, here[5]], obstacles.own, touch=False) or arm.hits(up, obstacles.others, touch=False):
                    self.why['not free above'] += 1
                    continue
                top = max(site[2] + rise, grasp['site'][2] + .004)
                over = arm.ik([*grasp['site'][:2], top], grasp['heading'], end, grasp['pitch'])
                if over is None:
                    continue
                over = np.r_[over, grasp['opened']]
                aside, turn = np.linalg.norm(arm.site(over)[:3] - arm.site(up)[:3]), np.abs(over - up)[:5].max()
                seconds = [.35, max(.3, grasping.leg_seconds(turn, aside, last=False)), max(.3, 1.5 * math.sqrt(min(1., (top - grasp['site'][2]) / .05)))]
                way = np.clip(grasping.smooth_way([here, up, over, end], np.zeros(6), seconds), self.trial.limits[:, 0], self.trial.limits[:, 1])
                after = way[round(.35 / DT)::25]
                problem = next((name for name, bad in (('meets a neighbour', lambda: any(arm.hits(q, obstacles.others, touch=bool(np.linalg.norm(arm.site(q)[:3] - grasp['site'][:3]) < grasping.SOFT)) for q in after)),
                                                       ('meets the piece', lambda: any(arm.hits(q, obstacles.own, touch=True) for q in after)), ('camera', lambda: not arm.camera_clear(after, obstacles.others)),
                                                       ('itself', lambda: not arm.passes_itself([here, *after, end]))) if bad()), None)
                if problem:
                    self.why[problem] += 1
                    continue
                found.append((sum(seconds), dict(grasp, cost=option[0], pose=np.r_[option[1], grasping.quaternion(option[2])], way=way, bend=rise)))
                break
            if looked == grasping.NEARBY:
                break
        return [plan for _, plan in sorted(found, key=lambda item: item[0])]

    def slides(self):
        """Whether the hand moved level before it had risen."""
        sites = np.array([self.arm.site(q)[:3] for q in self.recorder.q[self.from_tick::5]])
        if WATCH:
            print('hand', [np.round((s - sites[0]) * 1e3, 1).tolist() for s in sites[:60:4]], 'order', [np.round((self.arm.site(q)[:3] - sites[0]) * 1e3, 1).tolist() for q in self.recorder.requested[self.from_tick:self.from_tick + 300:20]], flush=True)
        away = np.flatnonzero(np.linalg.norm(sites[:, :2] - sites[0, :2], axis=1) > SLIDES)
        return bool(len(away) and sites[:away[0] + 1, 2].max() - sites[0, 2] < CLEAR)


class UpPlace(UpFirst, command_continuation.Place):
    """The same, and then the piece is placed."""


def up_first(command, begin, **_):
    make = UpPlace if command == 'place' else UpFirst
    first = make(begin(), np.zeros(7))
    first.toward = first.arm.site(first.demo.world.joints())
    first.look()
    plans = first.plans()
    if not plans:
        yield dict(kind='up and over', success=False, no_plan=True, why=f'no plan: no free way up and over {dict(first.why)}'), first
    for plan in plans[:4]:
        going = make(begin(), first.toward)
        going.stuck = going.stands = True  # The order comes back to the hand during the first moments.
        report = going.run('straight', plan=plan)
        report['kind'] = 'up and over'
        if report['success'] and going.slides():
            report.update(success=False, why='slides before it is clear')
        yield report, going
        if report['success']:
            return


class ComesDown(grasping.Early):
    """Never closes where it stands. For hands that are off on purpose: a tall piece could often be held from there too, but closing too high is the mistake to unlearn."""

    def closes(self):
        return False

    def in_place(self):
        return False


class ComesPlace(ComesDown, command_continuation.Place):
    """The same for a place that has not picked up its piece yet."""


def at_once(command, begin, pressed=False, closing=False, toward=None, tries=4, most=math.inf, **_):
    """The usual smallest move, and a hand that still moves gets going without a soft start."""
    trial = begin()
    toward = trial.demo.arm.site(trial.demo.recorder.request) if toward is None else toward
    make = ComesPlace if command == 'place' else ComesDown if OFF['now'] else grasping.Early
    for report, going in grasping.corrections(begin, toward, tries, pressed, closing and not OFF['now'], most, make=make):
        yield report if report.get('no_plan') or command == 'place' else command_continuation.Going.judged(going, report), going


def state_of(args, arm, name, seed, rng):
    """``explore``'s state for one job. Raises ``ValueError`` with the reason if there is none."""
    job = JOBS[name.split('/')[-1]]
    OFF['now'] = job['part'] != 'C' and job['kind'] != 'right'
    rng = np.random.default_rng(int(hashlib.sha256(job['name'].encode()).hexdigest()[:12], 16))
    recording = commands.load_trajectory(args.data / 'trajectories' / job['recording'])
    names, hashes = reserved_piles(args.data)
    if recording.doc['pile_id'] in names or recording.doc['pile_sha256'] in hashes:
        raise ValueError('a reserved pile')
    poses = recording['body_poses_xyz_wxyz'][0].astype(float)
    scene, limits = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes), np.asarray(arm.world.arm_limits(), float)
    reach = [i for i in np.random.default_rng(int(hashlib.sha256(job['pile'].encode()).hexdigest()[:8], 16)).permutation(len(poses)) if REACH[0] < np.hypot(*scene.centre(i)[:2]) < REACH[1]]
    looked, why = 0, Counter()
    for target in reach[job['turn']::job['of']]:  # Every job of a pile has pieces of its own.
        looked += 1
        if looked > PIECES:
            break
        if job.get('close') and not close_neighbour(scene, int(target)):
            why['no close neighbour'] += 1
            continue
        home = np.r_[arm.home[:5], arm.opened]
        found = right_grasp(arm, scene, int(target), home, limits)
        if not found:
            why['no grasp from home'] += 1
            continue
        probe = Start.__new__(Start)
        probe.arm, probe.job, probe.rng, probe.middle = arm, job, rng, scene.centre(int(target))
        spot = probe.place(*found)
        if spot is None:
            why['no room for the displaced hand'] += 1
            continue
        pixels = int(planner.WristViewAside(arm, scene).seen(spot[0], poses)[target])
        least, most = SEEN[job['view']] if job['part'] == 'E' else (PIXELS, math.inf)
        if not least <= pixels <= most:
            why['too little in view' if pixels < least else 'in view, but should not be'] += 1
            continue
        recording.command = dict(phrase='grasp', target_index=int(target), goal_xy=None)
        trial = PolicyTrial(arm, recording, None, None, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
        start = Start(arm, trial, job, rng)
        problem = start.go(spot[0], spot[1], limits)
        if not problem and job['part'] == 'C' and arm.site(trial.demo.recorder.q[-1])[2] - arm.site(np.r_[found[0]['at'], found[0]['opened']])[2] < .002:
            problem = 'stands as low as the grasp'
        if problem:
            why[problem] += 1
            continue
        break
    else:
        raise ValueError(f'no start: {dict(why)}')
    if looked > PIECES:
        raise ValueError(f'no start: {dict(why)}')
    recorder, tick, grasp = trial.demo.recorder, len(trial.demo.recorder.requested), found[0]
    here, right = arm.site(recorder.q[-1]), arm.site(np.r_[grasp['at'], grasp['opened']])
    turned = grasping.turn_between(here[3:], right[3:])
    miss = dict(part=job['part'], kind=job['kind'], how=job['how'] if job['part'] != 'C' else 'blocked', turned=job['turned'], side_mm=round(float(np.linalg.norm(here[:2] - right[:2]) * 1e3), 1), high_mm=round(float((here[2] - right[2]) * 1e3), 1),
                turn_deg=round(math.degrees(min(turned, math.pi - turned)), 1), order_under_mm=round(float((here[2] - arm.site(recorder.request)[2]) * 1e3), 1), pieces=len(poses), pixels=pixels // 4, looked_at=looked, lost=dict(why),
                size_mm=[round(float(v) * 1e3) for v in np.ptp(scene.clouds[target], axis=0)], close=close_neighbour(scene, int(target)), **{key: job[key] for key in ('view', 'jaws') if key in job})
    state = dict(id=f"{job['name']}", recording=job['recording'], late=None, tick=tick, policy_from_tick=tick, shift_mm=miss['side_mm'], seed=seed, weights=dict(name='recording'), source_state='recording', from_rest=False,
                 made=f"displaced, {job['kind']}" + (', turned' if job['turned'] else ''), miss=miss)

    def repeats(again):
        for _ in range(100):
            trial._tick(recorder.request)
            again._tick(again.demo.recorder.request)
        return np.array_equal(recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
    yield recording, trial, state, np.repeat(recorder.request[None].copy(), 50, 0), repeats


JOBS, OFF, WATCH, SAGS = {}, dict(now=False), bool(os.environ.get('WATCH')), .0027  # SAGS: middle height over the order in the first 23 recordings, metres.


def own_work(job):
    args, name, _ = job
    JOBS.update({row['name']: row for row in json.loads(args.whole_jobs.read_text())})
    demo_recorder.time = types.SimpleNamespace(perf_counter=time.process_time)
    commands.time = types.SimpleNamespace(time=time.process_time, strftime=time.strftime, sleep=time.sleep)
    commands.write_result = patient(commands.write_result)
    commands.load_trajectory = with_engine(patient(functools.partial(commands.load_trajectory, piles=args.data / 'piles', robots=args.data / 'robot')))
    commands.whole_state = state_of
    command_continuation.goings = up_first if JOBS[name.split('/')[-1]]['part'] == 'C' else at_once
    return commands.work(job)


def make_jobs(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('heaps', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--part', choices=KINDS, required=True)
    parser.add_argument('--pieces', type=int, nargs=2, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--per-pile', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args(argv)
    rng, names = np.random.default_rng([args.seed, *map(ord, args.part), *args.pieces]), reserved_piles(args.data)[0]
    piles = {pile: row for pile, row in json.loads(args.heaps.read_text()).items() if args.pieces[0] <= row['pieces'] <= args.pieces[1] and pile not in names}
    jobs, order = [], sorted(piles)
    for turn in range(args.per_pile):  # All piles once before any twice.
        for i in rng.permutation(len(order)):
            pile = order[i]
            kind = draw(rng, KINDS[args.part])
            recording = piles[pile]['recordings'][int(rng.integers(len(piles[pile]['recordings'])))][0]
            jobs.append(dict(name=f'{pile}-displaced-{args.part}{args.seed}-{turn}', pile=pile, recording=f'{pile}/{recording}', part=args.part, kind=kind, turned=bool((args.part == 'A' and kind in ('side', 'both') or args.part == 'E') and rng.random() < TURNED), how=draw(rng, COMES), turn=turn, of=args.per_pile,
                             **(dict(view=draw(rng, VIEWS), jaws=draw(rng, JAWS), close=bool(rng.random() < CLOSE)) if args.part == 'E' else {})))
    jobs = jobs[:args.count]
    args.out.write_text(json.dumps(jobs, indent=0))
    print(len(jobs), 'jobs on', len({job['pile'] for job in jobs}), 'of', len(piles), 'piles;', Counter((job['kind'], job['turned']) for job in jobs).most_common())


def table(out):
    rows, none, tried = [], Counter(), Counter()
    for path in (out / 'states').glob('*.json'):
        result = json.loads(path.read_text())
        found = [(state, row) for state in result['states'] for row in state.get('rows', ())]
        if not found:
            none[str(result.get('error'))[:46]] += 1
            continue
        state, row = found[0]
        miss = state['miss']
        tried[miss['part'], miss['kind'], miss['turned']] += 1
        rows.append((miss, row, result['seconds']))
    good = [(miss, row, s) for miss, row, s in rows if row.get('saved')]
    print(f'{len(rows) + sum(none.values())} jobs, {len(rows)} starts, {len(good)} recordings; process seconds per job {np.mean([s for *_, s in rows] or [0]):.0f}')
    print('no start:', none.most_common(6))
    print('no recording:', Counter(str(row.get('left_out') or row['why'])[:60] for _, row, _ in rows if not row.get('saved')).most_common(8))
    for key, count in sorted(tried.items()):
        some = [(miss, row) for miss, row, _ in good if (miss['part'], miss['kind'], miss['turned']) == key]
        q = lambda name: np.percentile([miss[name] for miss, _ in some], [10, 50, 90]).round(1).tolist() if some else '-'
        print(f"  {key[0]} {key[1]}{', turned' if key[2] else ''}: {len(some)} of {count}; sideways {q('side_mm')} high {q('high_mm')} turn {q('turn_deg')} order under {q('order_under_mm')} pixels {q('pixels')}; answers {dict(Counter(row['kind'] for _, row in some))}")


def main():
    if sys.argv[1] == 'jobs':
        return make_jobs(sys.argv[2:])
    if sys.argv[1] == 'table':
        return table(Path(sys.argv[2]))
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--processes', type=int, default=9)
    parser.add_argument('--limit', type=Path)
    parser.add_argument('--first', type=int)
    args = parser.parse_args(sys.argv[2:])
    args.out.mkdir(parents=True, exist_ok=True)
    listed = args.out / 'jobs.txt'
    listed.write_text(''.join(f"{job['pile']}/{job['name']}\n" for job in json.loads(args.jobs.read_text())[:args.first]))
    for path in (args.out / 'states').glob('*.json'):
        if of_machine(path):
            path.unlink()
    in_own_process = commands.in_own_process

    def started(job):
        job[0].whole_jobs = args.jobs.resolve()
        return in_own_process(job, own_work)
    commands.in_own_process = started
    commands.write_result = patient(commands.write_result)
    sys.argv = ['continue_commands.py', str(args.data), str(args.out), '--whole', str(listed), '--own-only', '--processes', str(args.processes), *(['--limit', str(args.limit)] if args.limit else [])]
    commands.main()


if __name__ == '__main__':
    main()
