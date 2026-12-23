"""Sliding and holding against textbook friction: python sliding_cases.py OUT.json [--only NAME] [--fasttests DIR]

Every case has an answer from Coulomb friction alone, so an engine setting is judged against that and not against
another setting. Solver settings come from the environment. World step 2 ms, as in recordings.

slope    a block or brick on a slope at a given share of the friction angle: below 1 it must stay, above 1 it must
         accelerate at g (sin a - mu cos a)
stop     thrown along a flat surface at v0: stops after v0^2 / (2 mu g)
groove   thrown along a V groove: two walls press harder than a floor, so it stops after v0^2 sin(h) / (2 mu g),
         h = half the opening angle
wedge    a brick wedged by two corners between a 48 and a 76 degree wall; the exact 2D force balance gives the share
         of friction needed: below 1 it must hold, above 1 nothing can hold it
stack    three blocks thrown together: they stop as one, without sliding on each other
top      only the upper of two blocks is thrown: it slides on the lower one until both move together
grip     a loaded brick held in the real gripper, which is then opened slowly: it must hold until twice the smaller
         jaw force times mu falls to its weight
drag     a loaded brick held in the gripper and dragged over the table: it must not slip in the jaws
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--only", default="")
parser.add_argument("--fasttests", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fasttests"))
args = parser.parse_args()
os.environ["FASTTESTS_STATIC_ENV"] = "1"
sys.path.insert(0, args.fasttests)
import legophys  # noqa: E402
import scenes as S  # noqa: E402
from lp_scene import DT, G, Scene, box, manifest, quat_axis, quat_rot  # noqa: E402

MU = .5
rows = []


def report(case, setting, measured, expected, unit, ok, **more):
    row = dict(case=case, setting=setting, measured=round(float(measured), 5), expected=round(float(expected), 5), unit=unit, ok=bool(ok), **more)
    rows.append(row)
    print(json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump(dict(config=legophys.CONFIG, rows=rows), f, indent=1)


def piece(kind):
    """Manifest, and how far its lowest and highest points lie from the body origin."""
    if kind == "brick":
        man = S.catalog("3001")
        man = json.loads(json.dumps(man))
        man["material"]["friction"] = MU
        lone = legophys.World.from_catalog_part(json.dumps(man), xyz=[0, 0, 1.], wxyz=[1., 0, 0, 0])
        low, high = lone.body_mass_properties()[0]["collision_bounds_m"]
        return man, -low[2], high[2]
    half = {"cube": [.004, .004, .004], "block": [.016, .008, .0048]}[kind]
    return box(kind, half, friction=MU), half[2], half[2]


def flat_scene(theta, items, start=.2, length=.6):
    """Items (manifest, below, above, yaw) stacked on a slope; returns world, downhill direction, start height."""
    sc = Scene()
    surface, d, n = S.slab(theta, [-.2, 0, S.FLOOR + .008], length=length, width=.12)
    sc.add(S.env_manifest([surface], friction=MU), [0, 0, 0])
    height = 0.
    for man, below, above, yaw in items:
        height += below + 1e-7
        at = np.array([-.2, 0, S.FLOOR + .008]) + start * d + height * n
        sc.add(man, at, S.quat_mul(quat_axis([0, 1, 0], -theta), quat_axis([0, 0, 1], yaw)))
        height += above
    return sc.build(), d, n


def follow(world, seconds, every=1):
    out = [np.asarray(world.poses())]
    for _ in range(int(round(seconds / DT)) // every):
        world.step(every)
        out.append(np.asarray(world.poses()))
    return np.asarray(out)


def slope():
    for kind in ("cube", "block", "brick"):
        for yaw in (0., .4):
            for share in (.95, .99, 1.01, 1.05, 1.3):
                theta = math.atan(share * MU)
                man, below, above = piece(kind)
                world, d, n = flat_scene(theta, [(man, below, above, yaw)], start=.45)
                path = (follow(world, .6)[:, 1, :3])
                along = -(path - path[0]) @ d
                t = np.arange(len(path)) * DT
                name = f"{kind} yaw {yaw} share {share}"
                if share < 1:
                    moved = (along[-1] - along[25]) * 1e3
                    report("slope", name, moved, 0., "mm moved in 0.55 s", abs(moved) < .05)
                else:
                    keep = t >= .05
                    accel = 2 * np.polyfit(t[keep], along[keep], 2)[0]
                    want = G * (math.sin(theta) - MU * math.cos(theta))
                    report("slope", name, accel, want, "m/s2", abs(accel - want) < max(.02 * want, .01))


def stop():
    for kind in ("cube", "block", "brick"):
        for yaw in (0., .4):
            for v0 in (.1, .4):
                man, below, above = piece(kind)
                world, d, _ = flat_scene(0., [(man, below, above, yaw)], start=.1)
                world.step(25)
                begin = np.asarray(world.poses())[1, :3]
                v = np.asarray(world.velocities())
                v[1] = [v0, 0, 0, 0, 0, 0]
                world.set_velocities(v.tolist())
                path = follow(world, .5)
                far = float((path[-1, 1, :3] - begin) @ d) * 1e3
                want = v0 ** 2 / (2 * MU * G) * 1e3
                step = v0 * DT * 1e3
                turn = 2 * math.degrees(math.acos(min(1., abs(float(path[0, 1, 3:] @ path[-1, 1, 3:])))))
                report("stop", f"{kind} yaw {yaw} v0 {v0}", far, want, "mm", abs(far - want) < max(step, .03 * want), turned_deg=round(turn, 3))


def groove():
    for opening in (60., 90., 120.):
        h = math.radians(opening / 2)
        v0 = .4
        sc = Scene()
        length = .5
        walls = []
        floor = np.array([-.1, 0, S.FLOOR + .004])
        for side in (1, -1):
            along = np.array([0, side * math.sin(h), math.cos(h)])
            normal = np.array([0, -side * math.cos(h), math.sin(h)])
            points = [floor + a * along - b * normal + [x, 0, 0] for x in (0, length) for a in (0, .05) for b in (0, .006)]
            walls.append(S.hull_shape(points))
        sc.add(S.env_manifest(walls, friction=MU), [0, 0, 0])
        # A bar whose cross-section is a kite with faces along both walls.
        w = .008
        up = [np.array([y * math.sin(h) * w, y and math.cos(h) * w]) for y in (0, 1, -1)]
        section = [[0., 0.], [up[1][0], up[1][1]], [up[2][0], up[2][1]], [0., 2 * w * math.cos(h)]]
        verts = np.array([[x, y, z] for x in (-.01, .01) for y, z in section])
        verts[:, 2] -= w * math.cos(h)
        bar = manifest("bar", [("hull", verts)], friction=MU)
        sc.add(bar, floor + [.05, 0, w * math.cos(h) + 1e-6])
        world = sc.build()
        world.step(50)
        begin = np.asarray(world.poses())[1, :3]
        v = np.asarray(world.velocities())
        v[1] = [v0, 0, 0, 0, 0, 0]
        world.set_velocities(v.tolist())
        path = follow(world, .5)
        far = float(path[-1, 1, 0] - begin[0]) * 1e3
        want = v0 ** 2 * math.sin(h) / (2 * MU * G) * 1e3
        report("groove", f"opening {opening:.0f}", far, want, "mm", abs(far - want) < max(v0 * DT * 1e3, .03 * want), rise_mm=round(float(path[:, 1, 2].max() - begin[2]) * 1e3, 4))


def wedge():
    for share in (.6, .88, .95, .99, 1.01, 1.02):
        phi = S.ladder_phi(share, MU)
        exact = S.ladder_fraction(phi, MU)
        sc = Scene()
        C, _ = S.ladder_pose(phi)
        a, b = math.radians(48), math.radians(76)
        v0 = np.array([0., 0, S.FLOOR + .02])
        dl, nl = np.array([-math.cos(a), 0, math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)])
        dr, nr = np.array([math.cos(b), 0, math.sin(b)]), np.array([-math.sin(b), 0, math.cos(b)])
        sc.add(S.env_manifest(S.wedge_walls(v0, dl, nl, dr, nr), friction=MU), [0, 0, 0])
        sc.add(box("brick", [.0039, .0039, .0048], friction=MU), v0 + [C[0], 0, C[1]], quat_axis([0, 1, 0], -phi))
        path = follow(sc.build(), 1.5)
        moved = float(np.linalg.norm(path[-1, 1, :3] - path[10, 1, :3])) * 1e3
        holds = exact < 1
        report("wedge", f"needs {exact:.3f} of friction", moved, 0. if holds else math.nan, "mm moved in 1.5 s", moved < .05 if holds else moved > .05, must="hold" if holds else "slip")


def stack():
    for kind in ("block", "brick"):
        for yaw in (0., .4):
            v0 = .3
            man, below, above = piece(kind)
            world, d, _ = flat_scene(0., [(man, below, above, yaw)] * 3 if kind == "block" else [(man, below, above, yaw), (man, below, above, yaw + math.pi / 4), (man, below, above, yaw)], start=.1)
            world.step(50)
            begin = np.asarray(world.poses())[1:, :3]
            v = np.asarray(world.velocities())
            v[1:] = [v0, 0, 0, 0, 0, 0]
            world.set_velocities(v.tolist())
            path = follow(world, .5)
            far = (path[-1, 1:, :3] - begin) @ d * 1e3
            want = v0 ** 2 / (2 * MU * G) * 1e3
            slip = float(np.ptp(far))
            report("stack", f"{kind} yaw {yaw}", far[0], want, "mm", abs(far[0] - want) < max(v0 * DT * 1e3, .03 * want) and slip < .1, slip_between_mm=round(slip, 4))


def top():
    """Lower block lies on the slab with the same mu, so it cannot be dragged along: friction below exceeds friction above."""
    for kind in ("block", "brick"):
        v0 = .3
        man, below, above = piece(kind)
        flat = box("plate", [.05, .03, .003], friction=MU)
        world, d, _ = flat_scene(0., [(flat, .003, .003, 0.), (man, below, above, .2)], start=.1)
        world.step(50)
        begin = np.asarray(world.poses())[1:, :3]
        v = np.asarray(world.velocities())
        v[2] = [v0, 0, 0, 0, 0, 0]
        world.set_velocities(v.tolist())
        path = follow(world, .5)
        far = (path[-1, 1:, :3] - begin) @ d * 1e3
        want = v0 ** 2 / (2 * MU * G) * 1e3
        report("top", kind, far[1], want, "mm", abs(far[1] - want) < max(v0 * DT * 1e3, .03 * want) and abs(far[0]) < .05, lower_moved_mm=round(float(far[0]), 4))


def gripped(mass):
    fx = json.load(open(os.path.join(args.fasttests, "fixtures", "grasp_3003_0p2_0p05.json")))
    scene = json.loads(fx["compiled"]["description"])
    ratio = DT / scene["dt"]
    scene["dt"] = DT
    world = legophys.World.from_compiled(fx["compiled"]["xml"], json.dumps(scene))
    man = fx["parts"][0]["manifest"]
    scale = mass / man["inertial"]["mass_kg"]
    man["inertial"]["mass_kg"] = mass
    man["inertial"]["diagonal_kg_m2"] = [x * scale for x in man["inertial"]["diagonal_kg_m2"]]
    body = world.add_catalog_part(json.dumps(man), fx["parts"][0]["xyz"], fx["parts"][0]["wxyz"])
    plan = [(np.asarray(g, float), int(round(t / ratio))) for g, t in fx["schedule"]]
    return world, body, plan


def inside(world, body):
    jaw, part = np.asarray(world.arm_poses())[4], np.asarray(world.poses())[body - 1]
    return quat_rot(jaw[3:]).T @ (part[:3] - jaw[:3])


def ramp(world, a, b, ticks, watch=None):
    for k in range(1, ticks + 1):
        s = k / ticks
        world.control((a + (b - a) * (3 * s * s - 2 * s ** 3)).tolist())
        world.step(1)
        if watch:
            watch()


def grip():
    """Pair friction of jaw and brick is 1 (the larger of the two)."""
    for mass in (.03, .1):
        world, body, plan = gripped(mass)
        for goal, ticks in plan[:5]:
            world.control(goal.tolist())
            world.step(ticks)
        rest = np.asarray(world.poses())[body - 1, 2]
        ramp(world, plan[4][0], plan[5][0], 1500)
        world.step(250)
        up = np.asarray(world.poses())[body - 1, 2] - rest
        anchor, held = inside(world, body), float(min(world.jaw_loads(body)))
        goal, onset = plan[5][0].copy(), None
        contact = np.asarray(world.joints())[5]
        history = []
        goal[5] = contact - .02
        ramp(world, plan[5][0], goal, 500)
        for _ in range(6000):
            goal[5] += .02 / 4000
            world.control(goal.tolist())
            world.step(1)
            slip = float(np.linalg.norm(inside(world, body) - anchor)) * 1e3
            history.append((float(min(world.jaw_loads(body))), slip))
            if slip > .5:
                break
        # World.jaw_loads divides the last of four 0.5 ms solver steps' impulse by the whole 2 ms tick.
        substeps = round(DT / .0005)
        held *= substeps
        history = [(load * substeps, slip) for load, slip in history]
        last = held
        for load, slip in history:
            if slip > history[0][1] + .005:
                onset = last
                break
            last = load
        need = mass * G / 2
        report("grip", f"mass {mass} kg", np.nan if onset is None else onset, need, "N per jaw, last value before slipping", onset is not None and .9 * need < onset < need + .15,
               lifted_mm=round(up * 1e3, 2), squeeze_N=round(held, 2), last_ticks=[(round(a, 3), round(b, 4)) for a, b in history[-10:]])


def drag():
    for mass in (.0015, .03, .1):
        world, body, plan = gripped(mass)
        for goal, ticks in plan[:5]:
            world.control(goal.tolist())
            world.step(ticks)
        anchor, start = inside(world, body), np.asarray(world.poses())[body - 1, :3]
        slips = []
        goal = plan[4][0].copy()
        goal[0] += .3
        ramp(world, plan[4][0], goal, 500, lambda: slips.append(np.linalg.norm(inside(world, body) - anchor) * 1e3))
        print("slip path mm", np.round(slips[::50], 4).tolist())
        moved = np.linalg.norm(np.asarray(world.poses())[body - 1, :3] - start) * 1e3
        report("drag", f"mass {mass} kg", max(slips), 0., "mm slip in the jaws", max(slips) < .1 and moved > 40, dragged_mm=round(float(moved), 1), jaw_N=[round(float(x), 2) for x in world.jaw_loads(body)], table_drag_N=round(mass * G, 2))


clock = time.time()
for case in (slope, stop, groove, wedge, stack, top, grip, drag):
    if args.only and case.__name__ not in args.only.split(","):
        continue
    try:
        case()
    except Exception as error:
        print("CASE FAILED TO RUN", case.__name__, repr(error), flush=True)
        rows.append(dict(case=case.__name__, setting="did not run", ok=False, error=repr(error)))
print(f"{sum(r['ok'] for r in rows)}/{len(rows)} ok, {time.time() - clock:.0f} s")
