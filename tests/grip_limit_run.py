"""Stepping behind test_grip_limit.py: a block pinched between the jaws and lifted. usage: grip_limit_run.py FRICTION GRAMS   (prints JSON)

Settings come from the environment, read once by the engine. The largest weight the grip can carry follows from the
measured normal forces and their directions (two friction cones), not from the solver's friction forces.
"""
import copy
import json
from pathlib import Path
import sys

import legophys
import numpy as np

FIXTURE = json.loads((Path(__file__).parents[1] / 'rust/legophys/fasttests/fixtures/grasp_3003_0p2_0p05.json').read_text())
DT, LIFT_S, BLOCK = .002, 2., 2  # Body 1 of the fixture is a parked placeholder.


def main(friction, grams):
    description = json.loads(FIXTURE['compiled']['description'])
    description['dt'] = DT
    jaw = 'friction="1 5e-3 5e-4"'
    assert jaw in FIXTURE['compiled']['xml']
    world = legophys.World.from_compiled(FIXTURE['compiled']['xml'].replace(jaw, f'friction="{friction} 5e-3 5e-4"'), json.dumps(description))
    part = copy.deepcopy(FIXTURE['parts'][0])
    inertial = part['manifest']['inertial']
    scale = grams / 1e3 / inertial['mass_kg']
    inertial['mass_kg'] *= scale
    inertial['diagonal_kg_m2'] = [x * scale for x in inertial['diagonal_kg_m2']]
    world.add_catalog_part(json.dumps(part['manifest']), part['xyz'], part['wxyz'])
    world.configure_impulse_ledger()
    schedule = FIXTURE['schedule']
    for goal, ticks in schedule[:5]:
        world.control(goal)
        world.step(int(ticks * .0005 / DT))
    low, high, ticks = np.asarray(schedule[4][0]), np.asarray(schedule[5][0]), round(LIFT_S / DT)
    piece = lambda: np.asarray(world.poses()[BLOCK - 1][:3])
    hand = lambda: np.asarray(world.arm_poses()[4][:3])
    start, start_hand, forces = piece(), hand(), []
    for k in range(ticks + 500):
        u = min(1., (k + 1) / ticks)
        world.control((low + (high - low) * u ** 3 * (10 - 15 * u + 6 * u * u)).tolist())
        world.step(1)
        carry = load = 0.
        for block_is_a, other, _, _, normal in world.last_contact_impulses(BLOCK)[0]:
            force = np.asarray(normal) / DT * (-1 if block_is_a else 1)
            size = np.linalg.norm(force)
            if other == 'arm' and size:
                up = force[2] / size
                load += size
                carry += size * (up + friction * np.sqrt(max(0., 1 - up * up)))
        if load:
            forces.append((load, carry))
    load, carry = np.array(forces).T if forces else (np.zeros(1), np.full(1, np.nan))
    print(json.dumps(dict(weight_over_capacity=float(grams * 9.81e-3 / np.median(carry)), rose_mm=float((piece() - start)[2] * 1e3), hand_rose_mm=float((hand() - start_hand)[2] * 1e3),
                          jumps=int((np.abs(np.diff(load)) > .2 * np.median(load)).sum()))))


if __name__ == '__main__':
    main(float(sys.argv[1]), float(sys.argv[2]))
