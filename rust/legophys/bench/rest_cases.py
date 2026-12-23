"""Is anything wrongly held by LEGOPHYS_REST_REUSE? python rest_cases.py OUT.json DATA PILE [--only slope,tip,pull,hold]

Arm worlds with the arm parked (reuse acts only there), 2 ms ticks. Run once with the switch and once without.

slope   a block on a 45 degree-class slope (friction coefficient 1) at 99 to 105 % of the friction limit, 4 s
tip     a plank on two blocks, one drawn away slowly: it must fall as soon as that block lets go
pull    in a recorded dense pile the piece that carries most is drawn away at 2 mm/s for 4 s, then 1 s of rest
hold    the same pile left alone for 12 s; and a block at 99 % of the friction limit for 12 s
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "fasttests")]
import legophys  # noqa: E402
from lp_scene import DT, G, box, quat_axis  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("data")
parser.add_argument("pile")
parser.add_argument("--only", default="slope,tip,hold,pull")
args = parser.parse_args()
rows, ends = [], {}


def report(case, **row):
    row = dict(case=case, **row)
    rows.append(row)
    print(json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump(dict(config=legophys.CONFIG, reuse=os.environ.get("LEGOPHYS_REST_REUSE"), rows=rows), f, indent=1)
    np.savez_compressed(args.out + ".npz", **ends)


def arm_world(fixed=()):
    fx = json.load(open(os.path.join(HERE, "..", "fasttests", "fixtures", "grasp_3003_0p2_0p05.json")))
    scene = json.loads(fx["compiled"]["description"])
    scene["dt"] = DT
    for center, half, quat in fixed:
        scene["fixed"].append({"kind": "box", "pose": {"xyz": list(map(float, center)), "quat": list(map(float, quat))}, "size": list(map(float, half)), "vertices": []})
    world = legophys.World.from_compiled(fx["compiled"]["xml"], json.dumps(scene))
    world.control(world.joints())
    return world


def reused(world):
    if hasattr(world, "rest_counts"):
        return list(world.rest_counts())
    stats = world.active_stats() if hasattr(world, "active_stats") else {}
    return [int(stats.get("rest_reused", 0)), int(stats.get("rest_solved", 0))]


def run(world, seconds, drive=None, every=5, watch=None):
    path, before, clock = [np.asarray(world.poses())], reused(world), time.thread_time()
    n = int(round(seconds / DT))
    for k in range(n):
        if drive:
            # Draw the piece along at a steady speed: friction eats a velocity set once per tick, so follow a target.
            body, velocity = drive[0], np.asarray(drive[1][:3])
            if k == 0:
                origin, push = path[0][body, :3].copy(), 0.
            speed = np.linalg.norm(velocity)
            along = velocity / speed
            behind = speed * (k + 1) * DT - (np.asarray(world.poses())[body, :3] - origin) @ along
            push = float(np.clip(push + 100 * behind, 0., .3))
            v = np.asarray(world.velocities())
            v[body, :3] = push * along
            world.set_velocities(v.tolist())
        world.step(1)
        if watch:
            watch()
        if (k + 1) % every == 0:
            path.append(np.asarray(world.poses()))
    after = reused(world)
    return np.asarray(path), dict(ms=round((time.thread_time() - clock) / n * 1e3, 2), groups_reused=after[0] - before[0], groups_solved=after[1] - before[1])


def on_slope(share, kind=(.008, .008, .0048)):
    theta = math.atan(share)
    surface = np.array([.25, .1, .08])
    normal, down = np.array([-math.sin(theta), 0, math.cos(theta)]), -np.array([math.cos(theta), 0, math.sin(theta)])
    quat = quat_axis([0, 1, 0], -theta)
    world = arm_world([(surface - .01 * normal, (.08, .04, .01), quat)])
    world.add_catalog_part(json.dumps(box("block", list(kind), friction=.5)), (surface + (kind[2] + 1e-7) * normal).tolist(), quat)
    return world, theta, down


def slope():
    for share in (.99, 1.0002, 1.0005, 1.001, 1.01, 1.05):
        for start in ("still", "nudged"):
            world, theta, down = on_slope(share)
            if start == "nudged":
                v = np.asarray(world.velocities())
                v[-1] = [*(down * .005), 0, 0, 0]
                world.set_velocities(v.tolist())
            path, info = run(world, {1.01: 1., 1.05: .5}.get(share, 4.))
            moved = (path[:, -1, :3] - path[0, -1, :3]) @ down
            t = np.arange(len(path)) * 5 * DT
            should = G * (math.sin(theta) - math.cos(theta)) if share > 1 else 0.
            v0 = .005 if start == "nudged" else 0.
            stop = v0 ** 2 / (2 * G * (math.cos(theta) - math.sin(theta))) if share < 1 else None
            want = stop if share < 1 else v0 * t[-1] + .5 * should * t[-1] ** 2
            ends[f"slope_{share}_{start}"] = path[:, -1]
            report("slope", setting=f"{share:.1%} of the limit, {start}", moved_mm=round(moved[-1] * 1e3, 4), textbook_mm=round(want * 1e3, 4), seconds=round(t[-1], 1), **info)


def tip():
    """The foot turns as it is drawn, so its position does not say when support ends; the last contact does."""
    base, small, plank = -.003, [.008, .008, .0048], [.03, .008, .002]
    for speed in (.004, .02):
        for shift in range(8):
            world = arm_world()
            for x in (.22, .26):
                world.add_catalog_part(json.dumps(box("foot", small, friction=.5)), [x + shift * 1e-6, .1, base + small[2] + 1e-7], [1, 0, 0, 0])
            # Centre of mass between the feet: the plank stands on both until the right one is gone.
            top = world.add_catalog_part(json.dumps(box("plank", plank, friction=.5)), [.242 + shift * 1e-6, .1, base + 2 * small[2] + plank[2] + 2e-7], [1, 0, 0, 0])
            run(world, .5)
            touching = []
            path, info = run(world, .036 / speed, drive=(top - 2, [speed, 0, 0]), every=1,
                             watch=lambda: touching.append(any({a, b} == {top - 1, top} and gap < 5e-6 for a, b, gap in world.contacts())))
            tilt = 2 * np.degrees(np.arccos(np.clip(np.abs(path[1:, top - 1, 3:] @ path[0, top - 1, 3:]), 0, 1)))
            down = int(np.argmax(tilt > 5)) if tilt.max() > 5 else None
            last = int(np.where(touching[:down])[0].max())
            report("tip", setting=f"{speed * 1e3:.0f} mm/s, shift {shift} um", ms_from_last_contact_to_5_deg=None if down is None else (down - last) * 2, **info)


def dense():
    """The pile where its recording has just settled it, arm parked."""
    import arm_replay
    name = args.pile
    world, _, motion = arm_replay.build(args.data, name, 0)
    goals, _ = arm_replay.controls(world, motion)
    for goal in goals[:250]:
        world.control(goal.tolist())
        world.step(1)
    return world


def pull():
    first = np.asarray(dense().poses())
    world = dense()
    carried = np.zeros(len(first))
    for a, b, gap in world.contacts():
        if a and b and gap < 1e-5:
            carried[min(a - 1, b - 1, key=lambda i: first[i, 2])] += 1
    centre = first[:, :2].mean(0)
    for piece in np.argsort(-carried)[:3].tolist():
        world = dense()
        out = first[piece, :2] - centre
        out = out / max(np.linalg.norm(out), 1e-9) * .002
        start = np.asarray(world.poses())
        a, info = run(world, 4., drive=(piece, [*out, 0, 0, 0, 0]), every=25)
        b, rest = run(world, 1., every=25)
        path = np.concatenate([a, b[1:]])
        move = np.linalg.norm(path[-1, :, :3] - start[:, :3], axis=1) * 1e3
        others = np.delete(move, piece)
        ends[f"pull_{piece}"] = path
        report("pull", piece=piece, piece_moved_mm=round(float(move[piece]), 2), others_moved_1mm=int((others > 1).sum()), others_total_mm=round(float(others.sum()), 1),
               end_speed_mm_s=round(float(np.abs(np.asarray(world.velocities())[:, :3]).max()) * 1e3, 5), after_ms=rest["ms"], **info)


def hold():
    world, _, down = on_slope(.99)
    path, info = run(world, 12.)
    report("hold", what="block at 99 % of the limit, 12 s", moved_um=round(float(np.abs((path[-1, -1, :3] - path[50, -1, :3])).max()) * 1e6, 4), **info)
    world = dense()
    path, info = run(world, 12., every=50)
    move = np.linalg.norm(path[-1, :, :3] - path[0, :, :3], axis=1) * 1e6
    half = np.linalg.norm(path[len(path) // 2, :, :3] - path[0, :, :3], axis=1) * 1e6
    ends["hold"] = path
    report("hold", what="dense pile, 12 s", moved_um_max=round(float(move.max()), 4), moved_um_max_at_6s=round(float(half.max()), 4), **info)


def knock():
    """A tower of four at rest; one block is knocked out at 1 m/s. Those above must start to fall in the same tick as without the switches."""
    side = [.008, .008, .0048]
    for out in range(3):
        world = arm_world()
        for k in range(4):
            last = world.add_catalog_part(json.dumps(box("block", side, friction=.5)), [.25, .1, -.003 + side[2] * (2 * k + 1) + 1e-7 * (k + 1)], [1, 0, 0, 0])
        run(world, 1.)
        first = last - 3
        v = np.asarray(world.velocities())
        v[first + out - 1, :3] = [0, 1., 0]
        world.set_velocities(v.tolist())
        path, info = run(world, .3, every=1)
        drop = (path[0, first + out:first + 3, 2] - path[:, first + out:first + 3, 2]) * 1e3
        report("knock", block_out=out, ticks_until_those_above_moved_1um=[int(np.argmax(np.linalg.norm(path[:, i, :3] - path[0, i, :3], axis=1) > 1e-6)) for i in range(first + out, first + 3)],
               fell_mm=drop[-1].round(3).tolist(), **info)


def load():
    """A recorded push in a dense pile: when does each piece the arm does not touch itself start to move (0.01 mm)?"""
    import arm_replay
    world, doc, motion = arm_replay.build(args.data, args.pile, 0)
    goals, _ = arm_replay.controls(world, motion)
    start, path, touched = np.asarray(world.poses()), [], set()
    phase = motion["tick_phase"][:len(goals)]
    stop = int(np.flatnonzero(phase == "push")[-1]) if (phase == "push").any() else len(goals)
    for goal in goals[:stop]:
        world.control(goal.tolist())
        world.step(1)
        path.append(np.asarray(world.poses())[:, :3])
        touched |= {b - 1 for _, b, _ in world.arm_contacts() if b}
    path = np.asarray(path)
    moved = np.linalg.norm(path - start[:, :3], axis=2) > 1e-5
    onset = [int(np.argmax(m)) if m.any() else -1 for m in moved.T]
    ends["load"] = np.array(onset)
    report("load", pile=args.pile, touched=sorted(map(int, touched)), pieces_moved=sum(x >= 0 for x in onset), onset={i: x for i, x in enumerate(onset) if x >= 0})


for name in args.only.split(","):
    globals()[name]()
