"""Which pieces the play page's planner cannot grasp although some hand can: finds gaps in what it searches.

usage: python scripts/find_missed_grasps.py WORKSPACE OUTPUT.jsonl (--piles pile_0001 ... | --crowded 10) [--pieces 12] [--above 2] [--seed 0]
       python scripts/find_missed_grasps.py WORKSPACE OUTPUT.jsonl --again EARLIER.jsonl      the same pieces; where a hand held before, only the planner is asked

Where the planner gives up on a piece, hands are put at random all around it, leaning and turned in every way that the arm
can. Those whose fingers have room come straight in, close, lift straight up and are judged by the page's own check. What
holds is a grasp that the planner should have found. That none of them holds does not prove that there is none.
Nothing here is for the planner itself: it takes minutes a piece. Only piles that the page may offer are used, and nothing is kept for training.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from so101 import all_grasps, arm_planner as planner, demo_recorder, finger_room, grasp_continuation as grasping
from so101.play import table as tables
from so101.play.piles import Piles

BACK = .035  # Metres along the fingers from which a hand comes straight in.
LEAST, MOST = math.radians(-88), math.radians(60)  # Leans: the hand toward the robot's far side nearly flat, and toward its near side.
HOLD_FRAMES, CLOSE_FRAMES, LIFT_FRAMES, WAY = 60, 25, 45, 8
BLOCK = 1000  # Hands asked at once whether they have room: with the many points of a large plate, all at once take more than 6 GB.
HIGHEST, LEAST_LIFT = (.15, .125, .1, .075, .05, .025), .02  # Metres that the hand goes up at most, whatever is within reach; and before it may stop.
RESTS, FREE_FRAMES = .1, 6  # Share of its weight that the pile may still carry of a lifted piece, as in the page's verdict; and frames that it has to stay so.
CARRIED = .03  # Metres that another piece may come up at most.


def drawn(arm, scene, target, rng, count):
    """Random hands with a point of the piece near the middle of their pads, as options like those of ``nearest_grasps``."""
    cloud, x, y = scene.clouds[target], *scene.centre(target)[:2]
    seed, options = np.r_[math.atan2(y, x), arm.home[1:5], 0.], []
    for _ in range(count):
        pitch, heading = rng.uniform(LEAST, MOST), rng.uniform(-math.pi, math.pi)
        lean = arm.lean(seed, pitch)
        turn = lean @ planner.rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
        options.append((0., cloud[rng.integers(len(cloud))] + turn @ np.array([rng.uniform(-.012, .012), rng.uniform(-.004, .004), rng.uniform(-.006, .008)]), turn, lean, heading, pitch))
    return options


def hands(arm, scene, target, rng, count, most, patience):
    """``(hands, drawn with room)``: of ``count`` random ones up to ``most`` whose fingers have room at the piece and on a straight way in, each as joints from far to near."""
    obstacles, options = grasping.Obstacles(scene, target), drawn(arm, scene, target, rng, count)
    beside = all_grasps.Pile(scene).beside(target)
    blocks = [finger_room.room(arm, options[i:i + BLOCK], scene.clouds[target], beside) for i in range(0, len(options), BLOCK)]
    free, first = (np.concatenate(answers) for answers in zip(*blocks))
    left, found, began = np.flatnonzero(free & (first < finger_room.CLOSING)), [], time.monotonic()
    x, y = scene.centre(target)[:2]
    seed = np.r_[math.atan2(y, x), arm.home[1:5], 0.]
    for i in left:
        if len(found) == most or time.monotonic() - began > patience:
            break
        _, at, turn, _, heading, pitch = options[i]
        q = arm.ik(at, heading, seed, pitch)
        if q is None:
            continue
        site = arm.site(np.r_[q, 0.])
        at, turn = site[:3], planner.rotation(site[3:])
        meets = arm.contact(at, turn, obstacles.own)
        if meets is None:
            continue
        opened = next((float(jaw) for jaw in (meets + .15, meets + .08, arm.opened) if jaw <= arm.opened + .1 and not any(arm.hand_hits(at, turn, float(j), obstacles.beside) for j in np.linspace(jaw, meets, 4))), None)
        if opened is None or arm.hand_hits(at, turn, opened, obstacles.own):
            continue
        way = []
        for back in np.linspace(0., BACK, WAY):  # From the piece outward: most fail near it.
            move = grasping.move_hand(arm, np.r_[q, opened], turn[:, 2] * back)
            if move is None or arm.hits(np.r_[move, opened], obstacles.others, touch=True) or arm.hits(np.r_[move, opened], obstacles.own, touch=True) or arm.jams(np.r_[move, opened]):
                break
            way.append(np.r_[move, opened])
        if len(way) == WAY and arm.camera_clear(way, obstacles.others):
            found.append(dict(way=np.array(way[::-1]), site=site, pitch=pitch, meets=meets, opened=opened))
    return found, len(left)


def holds(table, bodies, target, way):
    """``(whether this hand grasps the piece, by the page's own verdict, metres that the others moved at most)``."""
    table.q, table.jaw_set, table.trial, table.snapshot = np.array(way[0]), True, None, None
    table._fresh(bodies)
    table.begin('grasp', target)
    before, rows = np.array(table.demo.world.poses()), [way[0]]
    for a, b in zip(way, way[1:]):
        rows += [a + (b - a) * k / 4 for k in range(1, 5)]
    shut = np.r_[way[-1][:5], planner.CLOSED]
    rows += [way[-1] + (shut - way[-1]) * (k + 1) / CLOSE_FRAMES for k in range(CLOSE_FRAMES)] + [shut] * 10
    height, rise = next(((h, rise) for h in HIGHEST if (rise := grasping.straight_rise(table.arm, shut, h))), (0., None))
    if rise is None:
        return False, 0.
    rise = np.array([np.r_[row[:5], planner.CLOSED] for row in (shut, *rise)])
    up = [np.array([np.interp(u, np.linspace(0, 1, len(rise)), column) for column in rise.T]) for u in np.linspace(0, 1, round(LIFT_FRAMES * height / .05))]
    last, state, free = rows[0], {}, 0

    def go(row):
        nonlocal last, state
        state = table.step(np.array([last, row]))
        last = row
        return 'ended' in state
    ended = any(go(row) for row in rows)
    for number, row in enumerate(up):  # A long piece that is held at one end is free only when its other end is.
        if ended or (ended := go(row)):
            break
        links, resting = table.demo.recorder.carriers()
        free = free + 1 if set(planner.FINGERS) <= links and resting <= RESTS and (number + 1) * height / len(up) >= LEAST_LIFT else 0
        if free == FREE_FRAMES:
            ended = any(go(row) for _ in range(HOLD_FRAMES))
    if not ended:
        any(go(up[-1]) for _ in range(HOLD_FRAMES))
    good = bool(state.get('ended', {}).get('success'))
    table.running = False
    after = np.array(table.demo.world.poses())
    others = np.arange(len(after)) != target
    return good and not ((after - before)[others, 2] > CARRIED).any(), float(np.linalg.norm((after - before)[others, :3], axis=1).max(initial=0.))


def planned(table, bodies, target, patience):
    """What the page's planner says of this piece, from the arm's home, and how long it took."""
    table.q, table.jaw_set, table.trial, table.snapshot = np.array(table.home), False, None, None
    table._fresh(bodies)
    table.begin('grasp', target)
    began, told = time.monotonic(), dict(done=False)
    while not told['done']:
        told = table.plan(lambda: time.monotonic() - began > patience)
    table.running = False
    return dict(told, plan_s=round(time.monotonic() - began, 1), patience=time.monotonic() - began > patience)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--piles', nargs='+')
    which.add_argument('--crowded', type=int, help='so many piles of 80 pieces or more, drawn by --seed')
    which.add_argument('--again', type=Path)
    parser.add_argument('--part', type=int, nargs=2, default=(0, 1), help='K N: only every N-th pile from the K-th, for several processes')
    parser.add_argument('--pieces', type=int, default=12, help='of each pile')
    parser.add_argument('--above', type=int, default=2, help='others that may lie partly above a piece')
    parser.add_argument('--samples', type=int, default=30000, help='hands drawn for each piece')
    parser.add_argument('--most', type=int, default=40, help='hands carried out for each piece, until one holds')
    parser.add_argument('--patience', type=float, default=120., help='seconds for the planner')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    piles = Piles(args.workspace / 'data', args.workspace / 'play/prepared/index.json')
    earlier = [json.loads(line) for line in args.again.read_text().splitlines()] if args.again else []
    offered = {row['pile']: row['pieces'] for row in piles.rows()}
    if args.crowded:
        crowded = sorted(name for name, pieces in offered.items() if pieces >= 80)
        names = [crowded[i] for i in np.random.default_rng(args.seed).permutation(len(crowded))[:args.crowded]]
    else:
        names = args.piles or list(dict.fromkeys(row['pile'] for row in earlier))
    if wrong := [name for name in names if name not in offered]:
        raise SystemExit(f'reserved or unknown: {wrong}')
    done = {(row['pile'], row['target']) for row in map(json.loads, args.output.read_text().splitlines())} if args.output.exists() else set()
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, args.workspace / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
    with open(args.output, 'a') as out:
        for name in names[args.part[0]::args.part[1]]:
            record = piles.record(name)
            table.load(dict(parts=[record['raw'][part] for part in record['parts']], poses=record['poses'], walls=[]))  # An open table, as on the page.
            bodies = np.array(table.state()['bodies'])
            scene = planner.Scene(table.parts, bodies, [])
            if earlier:
                targets = [row['target'] for row in earlier if row['pile'] == name]
            else:
                targets = [i for i in range(len(bodies)) if np.linalg.norm(scene.centre(i)[:2]) > .14 and table.within_reach(scene.centre(i)) and planner.covered(scene, i) <= args.above]
                targets = [int(i) for i in np.random.default_rng([args.seed, int(name[5:])]).permutation(targets)[:args.pieces]]
            for target in targets:
                if (name, target) in done:
                    continue
                before = next((row for row in earlier if (row['pile'], row['target']) == (name, target)), None)
                try:
                    told = planned(table, bodies, target, args.patience)
                except (tables.Refused, demo_recorder.Failed) as error:
                    told = dict(found=False, tried=0, why=f'refused: {error}', plan_s=0., patience=False)
                row = dict(pile=name, target=target, name=record['names'][target], above=int(planner.covered(scene, target)), **{key: told[key] for key in ('found', 'tried', 'why', 'plan_s', 'patience')}, held=[], carried_out=0)
                if before and (before['held'] or 'hands_s' in before):  # The same hands would end the same.
                    row['held'], row['carried_out'] = before['held'], before['carried_out']
                elif not told['found']:
                    began, rng = time.monotonic(), np.random.default_rng([args.seed, int(name[5:]), target])
                    some, room = hands(table.arm, scene, target, rng, args.samples, args.most, 60.)
                    row.update(room=room, free=len(some))
                    for number in rng.permutation(len(some)):
                        hand = some[number]
                        good, moved = holds(table, bodies, target, hand['way'])
                        row['carried_out'] += 1
                        if good:
                            row['held'].append(dict(site=hand['site'].tolist(), pitch_deg=math.degrees(hand['pitch']), joints=hand['way'][-1].tolist(), meets=hand['meets'], opened=hand['opened'], others_moved_mm=round(moved * 1e3, 1)))
                            break
                    row['hands_s'] = round(time.monotonic() - began, 1)
                out.write(json.dumps(row) + '\n')
                out.flush()
                print(name, target, row['name'][:28], 'above', row['above'], 'found' if row['found'] else f"NOT FOUND ({row['why']}), {'MISSED: a hand held' if row['held'] else 'no hand held'} after {row['carried_out']} of {row.get('free')}", row['plan_s'], row.get('hands_s'), flush=True)


if __name__ == '__main__':
    main()
