"""Hard wake cases for per-piece freezing in a real dense pile, without the arm.

    python wake_cases.py DATA PILE OUT.json --pieces 5 --seed 0

For each chosen piece: pull it straight up out of the pile at 0.2 m/s for 0.4 s (`lift`), drag it sideways at 0.15 m/s
for 0.4 s (`drag`), or drop it from 60 mm above the pile (`drop`); then let everything run for 0.8 s. The hang check
rebuilds the final poses under the reference settings (exact profile, no freezing) and runs 0.2 s: a piece left without
support falls. Freezing and solver settings of the runs themselves come from the environment as usual.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import legophys
import numpy as np
from so101.pile_state import load_pile


def build(pile, poses):
    world = legophys.World.from_catalog_part(pile.part_bytes[0].decode(), xyz=poses[0][:3].tolist(), wxyz=poses[0][3:].tolist())
    for c, h, q, friction in pile.static_boxes:
        world.add_static_box(c, h, q) if friction is None else world.add_static_box(c, h, q, friction)
    for raw, pose in zip(pile.part_bytes[1:], poses[1:]):
        world.add_catalog_part(raw.decode(), pose[:3].tolist(), pose[3:].tolist())
    return world


def hang(pile, path):
    poses = np.load(path)
    world = build(pile, poses)
    world.step(100)
    after = np.asarray(world.poses())
    move = np.linalg.norm(after[:, :3] - poses[:, :3], axis=1) * 1e3
    print("HANG " + json.dumps({"max_mm": round(float(move.max()), 3), "over_half_mm": int((move > .5).sum()), "worst": int(move.argmax())}))


def run(pile, piece, case):
    start = pile.poses.copy()
    if case == "drop":
        start[piece, :3] = [start[:, 0].mean() + .01, start[:, 1].mean(), start[:, 2].max() + .06]
    world = build(pile, start)
    clock, ticks = time.thread_time(), 0
    fastest, awake = 0., []

    def step():
        nonlocal fastest, ticks
        world.step(1)
        ticks += 1
        fastest = max(fastest, float(np.linalg.norm(np.asarray(world.velocities())[:, :3], axis=1).max()))
        if hasattr(world, "active_stats"):
            awake.append(int(world.active_stats()["active_now"]))

    pull = {"lift": [0., 0., .2], "drag": [.15, 0., 0.]}.get(case)
    if pull:
        for _ in range(50):
            step()
        for _ in range(200):
            v = world.velocities()
            v[piece] = [*pull, 0., 0., 0.]
            world.set_velocities(v)
            step()
    for _ in range(400):
        step()
    end = np.asarray(world.poses())
    move = np.linalg.norm(end[:, :3] - start[:, :3], axis=1) * 1e3
    others = np.delete(move, piece)
    speed = np.linalg.norm(np.asarray(world.velocities())[:, :3], axis=1).max()
    return end, {
        "piece": piece, "case": case, "ms": round((time.thread_time() - clock) / ticks * 1e3, 2), "moved_1mm": int((others > 1).sum()),
        "moved_5mm": int((others > 5).sum()), "largest_mm": round(float(others.max()), 2), "fastest_m_s": round(fastest, 3),
        "end_speed_m_s": round(float(speed), 5), "overlap_mm": round(max([-g for _, _, g in world.contacts()], default=0.) * 1e3, 3),
        "awake_max": max(awake[60:], default=None), "awake_mean": round(float(np.mean(awake)), 1) if awake else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("pile")
    parser.add_argument("out")
    parser.add_argument("--pieces", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hang")
    args = parser.parse_args()
    pile = load_pile(f"{args.data}/piles/{args.pile}")
    if args.hang:
        hang(pile, args.hang)
        return
    rng = np.random.default_rng(args.seed)
    chosen = rng.permutation(len(pile.poses))[:args.pieces].tolist()
    # Half the pieces at random, half those that carry most: the ones with most neighbours touching them from above.
    probe = build(pile, pile.poses)
    probe.step(1)
    height = pile.poses[:, 2]
    carried = np.zeros(len(height))
    for a, b, _ in probe.contacts():
        if a and b:
            low = min(a - 1, b - 1, key=lambda i: height[i])
            carried[low] += 1
    chosen = chosen[:args.pieces // 2] + np.argsort(-carried)[:args.pieces - args.pieces // 2].tolist()
    rows, ends = [], {}
    for piece in chosen:
        for case in ("lift", "drag", "drop"):
            end, row = run(pile, piece, case)
            ends[f"{piece}_{case}"] = end
            np.savez_compressed(args.out + ".ends.npz", start=pile.poses, **ends)
            np.save(args.out + ".npy", end)
            # The reference settings: the plain solver lets some wedged pieces slide that friction can hold.
            reference = {k: v for k, v in os.environ.items() if not k.startswith("LEGOPHYS_")}
            reference.update(LEGOPHYS_PROFILE="exact", LEGOPHYS_STICK_R1="1")
            check = subprocess.run([sys.executable, __file__, args.data, args.pile, args.out, "--hang", args.out + ".npy"], capture_output=True, text=True, env=reference)
            line = [x for x in check.stdout.splitlines() if x.startswith("HANG ")]
            row["hang"] = json.loads(line[0][5:]) if line else check.stderr[-300:]
            rows.append(row)
            print(json.dumps(row), flush=True)
            with open(args.out, "w") as f:
                json.dump({"config": legophys.CONFIG, "active": os.environ.get("LEGOPHYS_ACTIVE"), "pile": args.pile, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
