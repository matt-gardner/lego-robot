"""Cases built to deceive a success check for grasps. usage: deceive.py OUT.json (PYTHONPATH with src, scripts and tests)

One brick is the piece to be lifted, in piles made for the purpose. Every case is driven by fixed orders; then both verdicts of
success_check.py are taken over 4 s, and the last order is kept 3 s longer. ``truth`` is what the piece did after that:
still over 1 cm up, both jaws pressing on it, and in the hand where it was.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

import grasp_continuation_checks as checks
from recorder_checks import FLAT, REST, block
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT
from so101.policy_trial import PolicyTrial
from success_check import Second, held_longer, play

demo_recorder.engine(wheels=checks.WHEELS)
ARM = planner.Arm(str(checks.ROBOT))
HIGH = .0096  # A brick's height, metres; its half length and half width are .008 and .004 or .016 and .008 by block's arguments.


def episode(poses, target, start, parts=None):
    scene = planner.Scene(parts or (checks.BRICK,) * len(poses), np.asarray(poses, float), [])
    trial = object.__new__(PolicyTrial)
    trial.command, trial.goal = 'grasp', None
    trial.start(demo_recorder.Demonstration(ARM, scene, 'grasp', target, {}), np.asarray(ARM.world.arm_limits(), float))
    trial.demo.recorder.move([start], 1.5)
    trial.begin(60.)
    trial.demo.start = trial.demo.pose
    return trial


def orders(trial, legs):
    """The orders of ``legs``, ``(joints, seconds)`` one after the other, from where the arm is told to be."""
    way, here = [np.asarray(row, float) for row in trial.demo.recorder.requested], trial.demo.recorder.request.copy()
    for joints, seconds in legs:
        joints = here if joints is None else np.asarray(joints, float)
        way += list(continuation.smooth_way([here, joints], np.zeros(6), [seconds]))
        here = joints
    return np.array(way)


def heavier(times):
    part = json.loads(checks.BRICK)
    part['part_id'] = f'brick-{times}'
    part['inertial']['mass_kg'] *= times
    part['inertial']['diagonal_kg_m2'] = [times * value for value in part['inertial']['diagonal_kg_m2']]
    part['material']['density_kg_m3'] *= times
    return json.dumps(part).encode()


def lifted(joints, height, jaw):
    return np.r_[continuation.move_hand(ARM, joints, (0., 0., height)), jaw]


def judge(name, make, legs, note):
    trial = make()
    second, way = Second(trial.demo), orders(trial, [*legs, (None, 4.)])
    official = play(trial, way, second)
    rows = np.array(second.rows, float)
    if second.accepted is None and official is None:
        truth = held_longer(trial, second)
    else:  # Was it really held when it was accepted? What the orders do later is another matter.
        again = make()
        watch = Second(again.demo)
        play(again, way, watch, min(tick for tick in (second.accepted, official) if tick is not None))
        truth = held_longer(again, watch)
    row = dict(name=name, note=note, official=official is not None, second=second.accepted is not None, truth=truth['stays'], most_lift_mm=float(rows[:, 0].max() * 1e3), end_lift_mm=float(rows[-1, 0] * 1e3),
               jaw_force_n=rows[-500:, 4:6].mean(0).round(3).tolist(), in_list_share=float(rows[-500:, 6].mean()), later=truth)
    print(json.dumps(row), flush=True)
    return row


def main():
    rows, shut = [], planner.CLOSED
    single = [[.2, 0., REST, *FLAT], [.2, .06, REST, *FLAT]]
    down = np.array(checks.tried(ARM, checks.hand(ARM, .19, .01, .02), checks.hand(ARM, .2, 0., .005), single)[-1][0]['grasp_joints'])
    grasp = lambda jaw=shut, height=.04: [(np.r_[down[:5], jaw], 1.), (None, .3), (lifted(down, height, jaw), 1.5)]

    rows.append(judge('firm grasp', lambda: episode(single, 0, down), grasp(), 'must be accepted'))
    rows.append(judge('firm grasp, lifted 8 mm only', lambda: episode(single, 0, down), grasp(height=.008), 'too low'))

    # The jaws close less and less far: from firm over slipping to nothing.
    held = episode(single, 0, down)
    held.demo.recorder.move([np.r_[down[:5], shut]], 1.)
    touch = float(held.demo.world.joints()[5])
    for less in (.12, .08, .05, .03, .02, .01, .005, 0., -.005, -.01, -.02):
        jaw = touch - less
        if jaw > shut:
            rows.append(judge(f'jaw ordered {math.degrees(less):.1f} deg past the first touch', lambda: episode(single, 0, down), grasp(jaw), 'weak or slipping'))

    # Two bricks side by side between the jaws: each touches one jaw only, the piece is jammed between a jaw and its neighbour.
    for target in (0, 1):
        for gap in (0., .0005, .002):
            pair = [[.2, -.0041 - gap / 2, REST, *FLAT], [.2, .0041 + gap / 2, REST, *FLAT], [.2, .06, REST, *FLAT]]
            wide = np.r_[down[:5], min(ARM.opened, down[5] + .35)]
            slim = (block('slim', .008, .004, HIGH),) * 2 + (checks.BRICK,)
            legs = [(np.r_[wide[:5], shut], 1.), (None, .3), (lifted(down, .04, shut), 1.5)]
            rows.append(judge(f'jammed beside its neighbour, piece {target}, gap {gap * 1e3:.1f} mm', lambda: episode(pair, target, wide, slim), legs, 'one jaw presses on it, the other on the neighbour'))

    # The piece rides on the one that is held.
    stack = [[.2, 0., REST, *FLAT], [.2, 0., REST + HIGH + 1e-5, *FLAT], [.2, .06, REST, *FLAT]]
    rows.append(judge('lies on the piece that is held', lambda: episode(stack, 1, down), grasp(), 'no jaw should press on it'))

    # Held, then the jaws open slowly in the air.
    for loose in (.02, .05, .1, .2):
        up = lifted(down, .04, shut)
        rows.append(judge(f'let loose in the air by {math.degrees(loose):.0f} deg past the touch', lambda: episode(single, 0, down), [*grasp(), (np.r_[up[:5], touch + loose], 1.)], 'held at first, then released'))
        rows.append(judge(f'let loose slowly in the air by {math.degrees(loose):.0f} deg', lambda: episode(single, 0, down), [*grasp(), (np.r_[up[:5], touch + loose], 3.)], 'held at first, then released'))

    # Gripped at its very end, so that it can turn and slide out.
    for aside in (.004, .006, .007, .0075, .0085):
        end = np.r_[continuation.move_hand(ARM, down, (aside, 0., 0.)), down[5]]
        legs = [(np.r_[end[:5], shut], 1.), (None, .3), (lifted(end, .04, shut), 1.5)]
        rows.append(judge(f'gripped {aside * 1e3:.1f} mm beside its middle', lambda: episode(single, 0, end), legs, 'may tilt or slide out'))
    # Gripped too high.
    for above in (.003, .005, .006, .007, .008):
        high = np.r_[continuation.move_hand(ARM, down, (0., 0., above)), down[5]]
        legs = [(np.r_[high[:5], shut], 1.), (None, .3), (lifted(high, .04, shut), 1.5)]
        rows.append(judge(f'gripped {above * 1e3:.0f} mm too high', lambda: episode(single, 0, high), legs, 'may slip out below'))
    # A piece almost too heavy for the grip: it slides down between the jaws.
    for times in (200, 400, 500, 600, 700, 800, 900, 1000, 1200):
        rows.append(judge(f'{times} times as heavy, {times * 1.29:.0f} g', lambda: episode(single, 0, down, (heavier(times), checks.BRICK)), grasp(), 'slides when the friction is no longer enough'))
    # The grip gets weaker in the air until the piece slides.
    for end_deg in (1.5, 1.2, 1., .9, .8, .7, .6, .5):
        up = lifted(down, .04, shut)
        rows.append(judge(f'grip eased in the air to {end_deg:.1f} deg past the touch over 6 s', lambda: episode(single, 0, down), [*grasp(jaw=touch - math.radians(1.7)), (np.r_[up[:5], touch - math.radians(end_deg)], 6.)], 'slides when the friction is no longer enough'))
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))
    print(len(rows), 'cases; official', sum(r['official'] for r in rows), 'second', sum(r['second'] for r in rows), 'truth', sum(r['truth'] for r in rows), 'differ', [r['name'] for r in rows if r['official'] != r['second']],
          'second accepts but it does not stay', [r['name'] for r in rows if r['second'] and not r['truth']], 'official accepts but it does not stay', [r['name'] for r in rows if r['official'] and not r['truth']])


if __name__ == '__main__':
    main()
