"""Which pieces the play page's planner cannot grasp although some hand can: finds gaps in what it searches.

usage: python scripts/find_missed_grasps.py WORKSPACE OUTPUT.jsonl --piles pile_0001 ... [--pieces 12] [--seed 0]

Where the planner gives up on a piece, hands are put at random all around it, leaning and turned in every way that the arm
can. Those whose fingers have room close, lift straight up and are judged by the same check. What holds is a grasp that the
planner should have listed. Nothing here is for the planner itself: it takes minutes a piece.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner, demo_recorder, grasp_continuation as grasping
from so101.play import table as tables
from so101.play.piles import Piles

BACK = .035  # Metres along the fingers from which a hand comes straight in.
HOLD_FRAMES, CLOSE_FRAMES, LIFT_FRAMES = 60, 25, 45


def hands(arm, scene, target, rng, count):
    """Random hands with the piece between their jaws and room for the fingers on a straight way in, as joints from far to near."""
    obstacles, cloud, found = grasping.Obstacles(scene, target), scene.clouds[target], []
    around = math.atan2(*scene.centre(target)[1::-1])
    for _ in range(count):
        point, pitch, heading = cloud[rng.integers(len(cloud))], math.radians(rng.uniform(-88, 55)), rng.uniform(-math.pi, math.pi)
        seed = np.r_[around, arm.home[1:5], 0.]
        q = arm.ik(point, heading, seed, pitch)
        if q is None:
            continue
        for _ in range(4):
            q = np.r_[q, 0.][:6]
            site = arm.site(q)
            turn = planner.rotation(site[3:])
            at = point + turn @ np.array([rng.uniform(-.008, .008), 0., rng.uniform(-.006, .008)])
            meets = arm.contact(at, turn, obstacles.own)
            if meets is None:
                continue
            opened = next((float(jaw) for jaw in (meets + .15, meets + .08, arm.opened) if jaw <= arm.opened + .1 and not any(arm.hand_hits(at, turn, float(j), obstacles.beside) for j in np.linspace(jaw, meets, 4))), None)
            if opened is None or arm.hand_hits(at, turn, opened, obstacles.own):
                continue
            way = [move for back in np.linspace(BACK, 0., 8) if (move := grasping.move_hand(arm, np.r_[q[:5], opened], at + turn[:, 2] * back - site[:3])) is not None]
            if len(way) < 8 or any(arm.hits(np.r_[row, opened], obstacles.others, touch=True) for row in way) or not arm.camera_clear([np.r_[way[-1], opened]], obstacles.others):
                continue
            found.append((np.array([np.r_[row, opened] for row in way]), arm.site(np.r_[way[-1], opened]), pitch))
            break
    return found


def holds(table, bodies, target, way):
    """Whether this hand grasps the piece, by the page's own verdict."""
    table.q, table.jaw_set, table.trial, table.snapshot = np.array(way[0]), True, None, None
    table._fresh(bodies)
    table.begin('grasp', target)
    rows = [way[0] + (way[-1] - way[0]) * 0]
    for a, b in zip(way, way[1:]):
        rows += [a + (b - a) * k / 4 for k in range(1, 5)]
    shut = np.r_[way[-1][:5], planner.CLOSED]
    rows += [way[-1] + (shut - way[-1]) * (k + 1) / CLOSE_FRAMES for k in range(CLOSE_FRAMES)] + [shut] * 10
    rise = grasping.straight_rise(table.arm, shut, .05) or grasping.straight_rise(table.arm, shut, .025)
    if not rise:
        return False
    rise = np.array([np.r_[row, planner.CLOSED] for row in (shut[:5], *rise)])
    rows += [np.array([np.interp(u, np.linspace(0, 1, len(rise)), column) for column in rise.T]) for u in np.linspace(0, 1, LIFT_FRAMES)] + [rise[-1]] * HOLD_FRAMES
    last, before = rows[0], np.array(table.demo.world.poses())
    for row in rows:
        state = table.step(np.array([last, row]))
        last = row
        if 'ended' in state:
            break
    good = bool(state.get('ended', {}).get('success'))
    if not good:
        table.running = False
    after = np.array(table.demo.world.poses())
    others = np.delete(after[:, 2] - before[:, 2], target)
    return good and not (others > .03).any()  # Nothing else came up with it.


def planned(table, bodies, target, home, patience=60.):
    table.q, table.jaw_set, table.trial, table.snapshot = np.array(home), False, None, None
    table._fresh(bodies)
    table.begin('grasp', target)
    began, told = time.monotonic(), dict(done=False)
    while not told['done']:
        told = table.plan(lambda: time.monotonic() - began > patience)
    table.running = False
    return told


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--piles', nargs='+', required=True)
    parser.add_argument('--pieces', type=int, default=12)
    parser.add_argument('--samples', type=int, default=6000)
    parser.add_argument('--most', type=int, default=30, help='hands carried out for each piece')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    piles = Piles(args.workspace / 'data', args.workspace / 'play/prepared/index.json')
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, args.workspace / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
    with open(args.output, 'a') as out:
        for pile in args.piles:
            record, rng = piles.record(pile), np.random.default_rng([args.seed, int(pile[5:])])
            table.load(dict(parts=[record['raw'][name] for name in record['parts']], poses=record['poses'], walls=[]))
            bodies, home = np.array(table.state()['bodies']), np.array(table.home)
            scene = planner.Scene(table.parts, bodies, [])
            near = [i for i in range(len(bodies)) if .14 < np.linalg.norm(scene.centre(i)[:2]) < .33 and table.within_reach(scene.centre(i)) and np.ptp(scene.clouds[i], axis=0).min() < .02]
            for target in rng.permutation(near)[:args.pieces]:
                target = int(target)
                try:
                    told = planned(table, bodies, target, home)
                except (tables.Refused, demo_recorder.Failed) as error:
                    print(pile, target, error, flush=True)
                    continue
                row = dict(pile=pile, target=target, name=record['names'][target], over=int(planner.covered(scene, target)), found=told['found'], tried=told['tried'], why=told['why'], held=[])
                if not told['found']:
                    table._fresh(bodies)
                    options = hands(table.arm, scene, target, rng, args.samples)
                    row['free'] = len(options)
                    for way, site, pitch in [options[i] for i in rng.permutation(len(options))[:args.most]]:
                        if holds(table, bodies, target, way):
                            row['held'].append(dict(site=site.tolist(), pitch_deg=math.degrees(pitch), joints=way[-1].tolist()))
                out.write(json.dumps(row) + '\n')
                out.flush()
                print(pile, target, row['over'], 'found' if row['found'] else f"MISSED? free {row['free']} held {len(row['held'])} {told['why']}", flush=True)


if __name__ == '__main__':
    main()
