"""Stepping behind test_rest_reuse.py; the engine reads its settings once, so every setting needs its own process.

usage: rest_reuse_run.py motion LEDGER | balance | sequence NAMES | resume | impulses | slide SHARE   (settings from the environment; prints JSON)
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

import legophys
import numpy as np

FIXTURE = json.loads((Path(__file__).parents[1] / 'rust/legophys/fasttests/fixtures/pile_pick_top_ramped.json').read_text())
CLOSING = next(i for i, (goal, _) in enumerate(FIXTURE['schedule']) if goal[5] < -.17)


def build(shrink=0.):
    """The arm and 30 loose bricks at 2 ms; ``shrink`` lowers a few hull corners without touching the others."""
    description = json.loads(FIXTURE['compiled']['description'])
    description['dt'] = .002
    world = legophys.World.from_compiled(FIXTURE['compiled']['xml'], json.dumps(description))
    for part in FIXTURE['parts']:
        manifest = copy.deepcopy(part['manifest'])
        for shape in manifest['shapes']:
            if shape['kind'] == 'convex_hull' and shrink:
                corners = np.asarray(shape['vertices_m'])
                corners[len(corners) // 2] *= 1 - shrink
                shape['vertices_m'] = corners.tolist()
        world.add_catalog_part(json.dumps(manifest), part['xyz'], part['wxyz'])
    return world


def run(world, stages, digest):
    for goal, ticks in stages:
        world.control([float(q) for q in goal])
        for _ in range(ticks):
            world.step(1)
            digest.update(np.asarray(world.poses()).tobytes() + np.asarray(world.velocities()).tobytes() + np.asarray(world.joints()).tobytes())


def motion(ledger):
    """Settling, reaching, gripping and the start of a lift: resting, touched and carried pieces."""
    world, digest = build(), hashlib.sha256()
    if ledger:
        world.configure_impulse_ledger()
    schedule = FIXTURE['schedule']
    run(world, [(goal, ticks // 8) for goal, ticks in schedule[:CLOSING + 2]] + [(goal, 3) for goal, _ in schedule[CLOSING + 2:CLOSING + 60]], digest)
    return dict(digest=digest.hexdigest(), counts=world.rest_counts())


def balance():
    """Per resting piece, force and moment left over by the ledger, as shares of its weight and of weight times 1 cm."""
    world = build()
    run(world, [(FIXTURE['schedule'][0][0], 1000)], hashlib.sha256())
    before = world.rest_counts()
    world.configure_impulse_ledger()
    world.step(1)
    after, last = world.rest_counts(), world.impulse_ledger()['last_native_interval']
    count = len(world.poses())
    force, moment, couples = np.zeros((count + 1, 3)), np.zeros((count + 1, 3)), 0
    for row in last['pairs']:
        couples += row['producer'] == 'pile_rolling_resistance'
        for side, sign in (('a', -1), ('b', 1)):
            if row[side]['kind'] == 'pile':
                force[row[side]['body_id']] += sign * np.asarray(row['impulse_on_b_world_ns'])
                moment[row[side]['body_id']] += row[f'moment_on_{side}_about_reference_world_nms']
    weight = np.zeros(count + 1)
    for row in last['gravity']:
        weight[row['body_id']] = -row['impulse_world_ns'][2]
        force[row['body_id']] += row['impulse_world_ns']
    still = 1 + np.flatnonzero(np.abs(world.velocities()).max(1) < 1e-6)
    turning = max((np.linalg.norm(row['pure_couple_on_b_world_nms']) for row in last['pairs']), default=0.) / weight[1:].min() / .01
    return dict(reused=after[0] - before[0], solved=after[1] - before[1], still=len(still), couples=couples, pieces=count, largest_couple=float(turning),
                force=float((np.linalg.norm(force[still], axis=1) / weight[still]).max()),
                moment=float((np.linalg.norm(moment[still], axis=1) / weight[still] / .01).max()))


def sequence(names):
    """Digest of the last of several worlds built one after another, each freed before the next is made."""
    for name in names.split(','):
        world, digest = build(float(name)), hashlib.sha256()
        run(world, [(FIXTURE['schedule'][0][0], 60)], digest)
        del world
    return dict(digest=digest.hexdigest())


def press():
    """The hand is sent through the pile and the table and stays there; where it and the pieces end up."""
    world, digest, schedule = build(), hashlib.sha256(), FIXTURE['schedule']
    run(world, [(goal, ticks // 8) for goal, ticks in schedule[:CLOSING]], digest)
    down, pressed, depth, lowest = np.asarray(schedule[CLOSING - 1][0], float), 0, 0., np.inf
    start, height = np.asarray(world.joints(), float), lambda q: world.arm_fk(list(q), 4)[0][2]
    way = np.zeros(6)
    way[1] = np.sign(height(down + [0, .05, 0, 0, 0, 0]) - height(down)) * -1.
    for k in range(600):
        world.control((down + way * min(1., k / 300) * .5).tolist())
        world.step(1)
        digest.update(np.asarray(world.poses()).tobytes() + np.asarray(world.joints()).tobytes())
        pressed += any(body for _, body, _ in world.arm_contacts())
        depth, lowest = max(depth, world.arm_depth()), min(lowest, min(p[2] for p in world.poses()))
    return dict(digest=digest.hexdigest(), pressed_ticks=pressed, hand_depth_mm=depth * 1e3, lowest_mm=lowest * 1e3, fastest_joint_rad_s=float(np.abs(world.joint_velocities()).max()))


def resume():
    """Save while the jaws close and while they lift; go on, then again from the save in a new and in a used world."""
    schedule, out = FIXTURE['schedule'], []
    world = build()
    run(world, [(goal, ticks // 8) for goal, ticks in schedule[:CLOSING + 1]], hashlib.sha256())
    for stages in ([(schedule[CLOSING + 1][0], 60)], [(goal, 3) for goal, _ in schedule[CLOSING + 2:CLOSING + 40]]):
        saved, fresh = world.save(), legophys.World.restore(world.save())
        digests = [hashlib.sha256() for _ in range(3)]
        run(world, stages, digests[0])
        run(fresh, stages, digests[1])
        fresh.reset(saved)
        run(fresh, stages, digests[2])
        out.append([d.hexdigest() for d in digests])
    return out


def impulses():
    """Every body's contacts by `last_contact_impulses` and by the full ledger, while a piece is gripped and lifted."""
    world, schedule = build(), FIXTURE['schedule']
    world.configure_impulse_ledger()
    # The hand comes down on the pile; what it does to the pieces, and which it grips, differs between settings.
    run(world, [(goal, ticks // 8) for goal, ticks in schedule[:CLOSING - 1]] + [(schedule[CLOSING - 1][0], 50)], hashlib.sha256())
    different, kinds = 0, set()
    grip = [(goal, ticks // 8) for goal, ticks in schedule[CLOSING - 1:CLOSING + 1]]
    for goal, ticks in [(schedule[CLOSING - 1][0], 1)] * 20 + grip + [(schedule[CLOSING + 1][0], 1)] * 20 + [(goal, 1) for goal, _ in schedule[CLOSING + 2:CLOSING + 22]]:
        run(world, [(goal, ticks)], hashlib.sha256())
        for body in range(1, len(world.poses()) + 1):
            last = world.impulse_ledger(body_id=body)['last_native_interval']
            rows = []
            for row in last['pairs']:
                mine = row['a']['body_id'] == body
                other = row['b' if mine else 'a']
                rows.append((mine, other['kind'], other['link_id'] if other['kind'] == 'arm' else other['body_id'], row['impulse_on_b_world_ns'], row['normal_impulse_on_b_world_ns']))
                kinds.add(other['kind'])
            contacts, gravity = world.last_contact_impulses(body)
            different += [tuple(row) for row in contacts] != rows or [gravity] != [row['impulse_world_ns'] for row in last['gravity']]
    return dict(different=different, kinds=sorted(kinds))


def slide(share):
    """A block for one second on a slope at ``share`` of the friction limit (coefficient 1): distance slid."""
    sys.path.insert(0, str(Path(__file__).parents[1] / 'rust/legophys/fasttests'))
    from lp_scene import G, box, quat_axis  # Needs scipy, which the other cases do not.

    theta = np.arctan(share)
    normal, down = np.array([-np.sin(theta), 0, np.cos(theta)]), -np.array([np.cos(theta), 0, np.sin(theta)])
    surface, half, quat = np.array([.25, .1, .08]), [.008, .008, .0048], quat_axis([0, 1, 0], -theta)
    description = json.loads(FIXTURE['compiled']['description'])
    description['dt'] = .002
    description['fixed'].append(dict(kind='box', pose=dict(xyz=(surface - .01 * normal).tolist(), quat=[float(q) for q in quat]), size=[.08, .04, .01], vertices=[]))
    world = legophys.World.from_compiled(FIXTURE['compiled']['xml'], json.dumps(description))
    world.control(world.joints())
    world.add_catalog_part(json.dumps(box('block', half, friction=.5)), (surface + (half[2] + 1e-7) * normal).tolist(), quat)
    start = np.asarray(world.poses())[-1, :3]
    world.step(500)
    return dict(moved_mm=float((np.asarray(world.poses())[-1, :3] - start) @ down) * 1e3, counts=world.rest_counts(),
                textbook_mm=max(0., .5 * G * (np.sin(theta) - np.cos(theta))) * 1e3)


if __name__ == '__main__':
    what, *values = sys.argv[1:]
    print(json.dumps(dict(motion=lambda ledger: motion(int(ledger)), balance=balance, sequence=sequence, resume=resume, press=press, impulses=impulses, slide=lambda share: slide(float(share)))[what](*values)))
