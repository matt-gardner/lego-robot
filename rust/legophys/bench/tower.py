"""Collapse of a free-standing stack: python tower.py DATA PILE OUT.json [--shift SEED]

Eight bricks of one pile part stacked crosswise (studs do not lock), left to settle for 0.5 s, then the lowest but one
is driven sideways at 0.15 m/s for 0.4 s and everything runs on for 1.2 s. Records every piece's path every 10 ms.
Freezing and solver settings come from the environment.
"""
import argparse
import json
import time

import legophys
import numpy as np
from so101.pile_state import load_pile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("pile")
    parser.add_argument("out")
    parser.add_argument("--part", default="3001")
    parser.add_argument("--shift", type=int, default=0)
    args = parser.parse_args()
    pile = load_pile(f"{args.data}/piles/{args.pile}")
    raw = next(raw.decode() for pid, raw in zip(pile.part_ids, pile.part_bytes) if pid.startswith(args.part))
    rng = np.random.default_rng(args.shift)
    world, low = None, None
    for k in range(8):
        yaw = (np.pi / 4 if k % 2 else 0.) + (rng.normal(0, 1e-4) if args.shift else 0.)
        pose = [.0005 * (k % 3), .0004 * (k % 2), 0.], [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        if world is None:
            lone = legophys.World.from_catalog_part(raw, xyz=[0., 0., 1.], wxyz=[1., 0., 0., 0.])
            (_, _, bottom), (_, _, top) = lone.body_mass_properties()[0]["collision_bounds_m"]
            low = -.003 - bottom + 1e-6
            world = legophys.World.from_catalog_part(raw, xyz=[pose[0][0], pose[0][1], low], wxyz=pose[1])
        else:
            world.add_catalog_part(raw, [pose[0][0], pose[0][1], low + k * (top - bottom + 1e-6)], pose[1])
    clock, path, awake = time.thread_time(), [], []
    for tick in range(1050):
        if 250 <= tick < 450:
            v = world.velocities()
            v[1] = [.15, 0., 0., 0., 0., 0.]
            world.set_velocities(v)
        world.step(1)
        if tick % 5 == 0:
            path.append(world.poses())
            awake.append(int(world.active_stats()["active_now"]) if hasattr(world, "active_stats") else 8)
    path = np.asarray(path)
    np.savez_compressed(args.out + ".npz", path=path, awake=awake)
    end = path[-1]
    report = {"part": args.part, "config": legophys.CONFIG, "ms": round((time.thread_time() - clock) / 1050 * 1e3, 3),
              "settled_height_mm": np.round(path[49, :, 2] * 1e3, 2).tolist(), "end_height_mm": np.round(end[:, 2] * 1e3, 1).tolist(),
              "end_xy_mm": np.round(end[:, :2] * 1e3, 1).tolist(), "end_speed_m_s": float(np.abs(np.asarray(world.velocities())[:, :3]).max()),
              "awake": awake[::10]}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
