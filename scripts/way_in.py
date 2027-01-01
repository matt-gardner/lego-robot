#!/usr/bin/env python3
"""The way in to a piece: moments 30 to 120 mm before it, the hand as a policy brings it, and from there the planner's way that moves nothing before the jaws close.

    way_in.py DATA OUT --plays FOLDER --not-piles FILE... [--piles 40] [--each 2] [--processes 4]

The arm of a policy's play (FOLDER/attempts.jsonl, FOLDER/motion) moves again in another pile, turned about the robot's foot, with a piece of that pile lying where the
play's own piece lay. So the hand comes as it really does, with its height, its speed and its error. What it does there until its jaws would first close tells the kind:

    way in: straight on pushes    another piece moves over 10 mm, or the told one over 3 mm. The moment is before anything is touched.
    way in: straight on is right  nothing is touched

Others, which touch a little, are left out. Then the grasp, or the whole place, goes on from that moment. A grasp that moves any piece over 1 mm before the jaws close
is given up and the next one tried. OUT/states/PILE.json has a row for everything tried, OUT/trajectories what works.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import types
import zlib

import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from continue_commands import FARTHEST_ORDER, MOST_SPREADS, at_frames, keep, spreads
from held_states import planner_names, yield_to_plays
from planner_takeover import Moment
from play_places import FromRest, state_of
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.pile_state import load_pile
from so101.policy_trial import SETTLE_S

AWAY, UP, BESIDE, OVER = (.030, .120), .090, .030, .035  # Metres from the piece's middle to the hand; the most over it; within BESIDE and OVER the hand is at the piece, which is another lesson.
STRONG, OWN = .010, .003  # Metres that another piece, or the told one, moves where going straight on is wrong.
STILL, BEFORE_S = .001, .15  # Metres that a piece may move before the jaws close; seconds that a moment lies before the first touch.
HEIGHT, TURN, TURN_S = .012, .5, 1.5  # Metres that the new piece's middle may lie higher or lower than the old one's; radians that a play is turned at most, and seconds in which.
TRY_S, SITUATIONS = 90., 14
DETOUR, RISE = 1.5, .045  # A way longer than DETOUR times the straight one plus 25 mm, or rising more than RISE over both its ends, is a long way round.


def patterns(folder):
    """How the arm came to its piece in each play: its orders until the jaws first close, and where the piece lay as seen from the robot's foot."""
    found = []
    for line in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
        if line['command'] not in ('grasp', 'place'):
            continue
        with np.load(folder / 'motion' / f"{line['attempt']}.npz", allow_pickle=False) as file:
            orders, first = file['requested_joint_targets_rad'].astype(float), file['body_poses_xyz_wxyz'][0, line['target']].astype(float)
        begin = round(SETTLE_S / DT)
        shut = np.flatnonzero((orders[begin + 1:, 5] < grasping.SHUT) & (orders[begin:-1, 5] >= grasping.SHUT))
        if len(shut):
            found.append(dict(attempt=line['attempt'], pile=line['trajectory'].split('/')[0], orders=orders[:begin + int(shut[0])], origin=first[:3], success=line['success'], weights=line['weights'], decision_ticks=begin))
    return found


def turned(orders, begin, by):
    """The same motion with the robot's foot turned ``by`` radians, taken up smoothly at its beginning."""
    share = np.clip((np.arange(len(orders)) - begin) / (TURN_S / DT), 0., 1.)
    out = orders.copy()
    out[:, 0] += by * share * share * (3 - 2 * share)
    return out


def come_in(arm, scene, target, goal, orders, begin):
    """Play the orders. Returns the moments with a hand near the piece before anything was touched, ``(tick, Moment, how)``, and what then happened."""
    trial = FromRest(arm, scene, target, goal, requests=list(orders[:begin]), saved=False)
    demo, recorder, centre = trial.demo, trial.demo.recorder, scene.centre(target)
    recorder.touched_piece, moments, touched, start = 0, [], None, np.asarray(demo.world.poses(), float)
    moved = np.zeros(len(start))
    for tick in range(len(recorder.requested), len(orders)):
        trial._tick(orders[tick])
        if touched is None and grasping.arm_touches(demo.world):
            touched = len(recorder.requested)
        if len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            continue
        moved = np.linalg.norm(np.asarray(demo.world.poses(), float)[:, :3] - start[:, :3], axis=1)
        if touched is None and len(recorder.observations) % 3 == 0:
            hand = arm.site(demo.world.joints())[:3]
            level, up = float(np.linalg.norm(hand[:2] - centre[:2])), float(hand[2] - centre[2])
            if AWAY[0] <= math.hypot(level, up) <= AWAY[1] and up <= UP and (level > BESIDE or up > OVER):
                trial.begin(60.)
                moments.append((len(recorder.requested), Moment(trial), dict(level_mm=round(level * 1e3, 1), up_mm=round(up * 1e3, 1))))
        if touched is not None and (np.delete(moved, target).max(initial=0.) > STRONG or moved[target] > OWN):
            break
    others = float(np.delete(moved, target).max(initial=0.))
    kind = 'straight on is right' if touched is None else 'straight on pushes' if others > STRONG or moved[target] > OWN else None
    if touched is not None:
        moments = [row for row in moments if row[0] <= touched - BEFORE_S / DT]
    return moments, kind, dict(straight_others_mm=round(others * 1e3, 1), straight_own_mm=round(float(moved[target]) * 1e3, 1), touched_after_s=None if touched is None else round(touched * DT, 2))


def answer(args, arm, slot, moment, command, target, goal, state, whole):
    row, began, report, going, tries = dict(id=state['id'], command=command, goal=goal), time.time(), None, None, []

    def begin():
        return continuation.start_command(slot.begin(moment), command, target, goal, False)
    demo_recorder.ATTEMPT_LIMIT = TRY_S * args.patience
    try:
        for report, going in continuation.goings(command, begin):
            tries.append(report)
            if report['success'] or time.time() - began > TRY_S * args.patience:
                break
    except demo_recorder.Failed as error:
        report = dict(success=False, kind=None, why=str(error))
    demo_recorder.ATTEMPT_LIMIT = 3600.
    row.update(seconds=round(time.time() - began, 1), tries=[str(t.get('why'))[:70] for t in tries])
    if report is None or not report['success']:
        return dict(row, result='not answered: ' + str((report or {}).get('why'))[:80])
    took, tick = going.recorder, state['tick']
    before = np.asarray(moment.trial.demo.recorder.observations[-1][4], float)
    scene = planner.Scene(going.demo.scene.parts, before, going.demo.scene.walls)
    applied, joints, centre = np.asarray(took.applied[tick - 1]), np.asarray(took.q[tick]), scene.centre(target)
    told = dict(variant=0, command=command, target=int(target), goal=goal, reach_m=float(np.hypot(*centre[:2])), azimuth_rad=math.atan2(centre[1], centre[0]), tries=tries, kind=report['kind'], stuck=False,
                order_ahead=float((np.abs(np.degrees(applied - joints)[:5]) / FARTHEST_ORDER).max()), spreads=spreads(at_frames(took.requested, tick, 50), applied), moment='late', stage='near', differs='own', target_pixels=None)
    if told['order_ahead'] > 1 or told['spreads'] > MOST_SPREADS:
        return dict(row, result='the order was too far ahead of the hand' if told['order_ahead'] > 1 else 'the answer changes too abruptly')
    phases = list(map(str, took.tick_phase[tick:]))
    if 'close' not in phases:
        return dict(row, result='does not close')
    close = tick + phases.index('close')
    way = np.array([arm.site(took.q[k])[:3] for k in range(tick, close + 1, 10)])
    length, direct = float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum()), float(np.linalg.norm(way[-1] - way[0]))
    rise = float(way[:, 2].max() - max(way[0, 2], way[-1, 2]))
    at_close = next(np.asarray(seen[4], float) for seen in took.observations if round(seen[0] / DT) >= close)
    moved = float(np.linalg.norm(at_close[:, :3] - before[:, :3], axis=1).max())
    row.update(kind=report['kind'], way_mm=round(length * 1e3, 1), direct_mm=round(direct * 1e3, 1), rise_mm=round(rise * 1e3, 1), moved_before_closing_mm=round(moved * 1e3, 2), closes_after_s=round((close - tick) * DT, 2),
               roll_deg=round(float(np.degrees(took.q[close][4] - took.q[tick][4])), 1))
    if moved > 2 * STILL:
        return dict(row, result='moves a piece before the jaws close')
    if length > DETOUR * direct + .025 or rise > RISE:
        return dict(row, result='a long way round')
    twin = report.get('twin') or {}
    if twin.get('other_deg') is not None and abs(twin['wrist_deg']) > abs(twin['other_deg']) + 20:  # Also where the shorter side was tried and moved a piece: nothing in the picture says so.
        return dict(row, result='the wrist turns the long way round')
    saved = keep(args, types.SimpleNamespace(doc=whole), going, told, state)
    others = np.linalg.norm(np.asarray(going.demo.world.poses(), float)[:, :3] - before[:, :3], axis=1)
    others[target] = 0.
    return dict(row, result='saved', saved=saved, others_mm=round(float(others.max()) * 1e3, 1), seconds_long=round((len(took.requested) - tick) * DT, 2))


def one_pile(job):
    yield_to_plays()
    args, name = job
    path, rows, began = args.out / 'states' / f'{name}.json', [], time.process_time()
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = 3600.
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        arm.slanted, grasping.Continuation.careful = True, STILL
        rng = np.random.default_rng([args.seed, 23, zlib.crc32(name.encode())])
        pile, slot = load_pile(args.data / 'piles' / name), Slot()
        came = [pattern for pattern in patterns(args.plays) if pattern['pile'] != name]
        done, asked = Counter(), set()
        for number in range(SITUATIONS):
            if sum(done.values()) >= args.each:
                break
            pattern = came[int(rng.integers(len(came)))]
            by, origin = float(rng.uniform(-TURN, TURN)), pattern['origin']
            azimuth, radius = math.atan2(origin[1], origin[0]) + by, float(np.hypot(*origin[:2]))
            if not planner.REACH[0] - .01 <= radius or abs(azimuth) > planner.AZIMUTH:
                continue
            flat = planner.Scene(pile.part_bytes, pile.poses, [])
            crowd = cKDTree(np.array([flat.centre(i)[:2] for i in range(len(pile.poses))]))
            fits = [int(i) for i in rng.permutation(len(pile.poses)) if int(i) not in asked and (name, int(i)) not in args.used and abs(pile.poses[i][2] - origin[2]) < HEIGHT and not planner.covered(flat, i)]
            if not fits:
                continue
            target = max(fits[:4], key=lambda i: len(crowd.query_ball_point(flat.centre(i)[:2], .05)))  # Crowded ones first.
            placement = dict(target_azimuth_rad=azimuth, target_radius_m=radius, pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            scene = planner.place_scene(pile.part_bytes, pile.poses, [], target, *placement.values())  # An open table, as on the play page.
            if not planner.base_is_clear(arm, scene):
                continue
            scene = planner.Scene(pile.part_bytes, np.asarray(Demonstration(arm, scene, 'place', target, dict(goal=np.zeros(2)), saved=False).world.poses(), float), [])
            command = 'grasp' if rng.random() < 1 / 3 else 'place'
            goals = continuation.places_free(scene, target, 'place', rng, 1)
            if not goals:
                continue
            moments, kind, happened = come_in(arm, scene, target, goals[0], turned(pattern['orders'], pattern['decision_ticks'], by), pattern['decision_ticks'])
            row = dict(piece=target, pattern=pattern['attempt'], turned_deg=round(math.degrees(by)), kind_of_way=kind, moments=len(moments), pieces=len(pile.poses), **happened)
            if kind is None or not moments:
                rows.append(dict(row, result='touches only a little' if kind is None else 'no moment before the touch'))
                continue
            if kind == 'straight on is right' and done[kind] > done['straight on pushes'] - (zlib.crc32(name.encode()) % 2):  # About half and half over all piles.
                rows.append(dict(row, result='enough of this kind'))
                continue
            tick, moment, how = moments[int(rng.integers(len(moments)))]
            whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=[], placement=dict(placement, pieces_above=None))
            state = state_of(f'{name}-wayin{args.seed}-{number}-p{target}', tick, f'{name}/none', target, goals[0], f'way in: {kind}')
            asked.add(target)
            given = answer(args, arm, slot, moment, command, target, list(map(float, goals[0])) if command == 'place' else None, state, whole)
            rows.append(dict(row, **how, **given))
            done[kind] += given['result'] == 'saved'
    except Exception as error:  # noqa: BLE001 - one pile must not stop the others; the file tells it.
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    path.write_text(json.dumps(dict(job=name, rows=rows, seconds=round(time.process_time() - began, 1)), default=float, indent=1))
    return name, sum('saved' in row for row in rows), 'of', len(rows), dict(Counter(row['result'][:70] for row in rows)), round(time.process_time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--plays', type=Path, required=True)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True, help='files that name piles never to be used, in any form')
    parser.add_argument('--not-pieces', type=Path, help='a JSON list of [pile, piece] that must not be taught')
    parser.add_argument('--piles', type=int, default=40)
    parser.add_argument('--each', type=int, default=2, help='the most to save from one pile')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--patience', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    args.validation = False
    args.used = {(pile, int(piece)) for pile, piece in json.loads(args.not_pieces.read_text())} if args.not_pieces else set()
    for name in ('states', 'trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    names, hashes = reserved_piles(args.data)
    banned, jobs = set(names).union(*(planner_names(path) for path in args.not_piles)), []
    for path in sorted((args.data / 'piles').glob('pile_*/pile.json'), key=lambda path: hashlib.sha256(f'{args.seed} {path.parent.name}'.encode()).hexdigest()):  # The order of the others stays when piles are added.
        name = path.parent.name
        if len(jobs) == args.piles:
            break
        if name in banned or not int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5:  # The latter are only ever asked about.
            continue
        if 50 <= len(json.loads(path.read_text())['plan']) <= 170 and load_pile(path.parent).sha256 not in hashes:
            jobs.append(name)
    todo = [name for name in jobs if not (args.out / 'states' / f'{name}.json').exists()]
    print(len(jobs), 'piles;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(one_pile, [(args, name) for name in todo], chunksize=1):
            print(time.strftime('%H:%M:%S'), *row, flush=True)


if __name__ == '__main__':
    main()
