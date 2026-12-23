"""Grip force tick by tick over a recorded grasp or place: python grip_force.py DATA NAME OUT.npz [--split 4] [--jitter N]

Replays the recording up to the end of its lift and hold and stores, per tick from the close on, the moving jaw's
normal force, the squeeze its servo would give at rest, and where the target sits in the jaws. --split K runs the
world at 1/K of the recorded tick with every recorded joint target held for K ticks, so the motion asked for is the same.
"""
import argparse
import json
import time

import legophys
import numpy as np

import arm_replay


def rotate(q, v):
    w, u = q[0], np.asarray(q[1:])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("name")
    parser.add_argument("out")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--jitter", type=int, default=0)
    args = parser.parse_args()
    world, doc, motion = arm_replay.build(args.data, args.name, args.jitter, args.split)
    goals, _ = arm_replay.controls(world, motion)
    phase = motion["tick_phase"][:len(goals)]
    target = doc["command"]["target_index"]
    stop = int(np.where(np.isin(phase, ["lift", "hold"]))[0].max()) + 1
    close = int(np.argmax(phase == "close"))
    force, seat, height, clock = [], [], [], time.thread_time()
    for tick, goal in enumerate(goals[:stop]):
        world.control(goal.tolist())
        for _ in range(args.split):
            world.step(1)
            if tick < close:
                continue
            jaw, piece = np.asarray(world.arm_poses())[4], np.asarray(world.poses())[target]
            force.append(world.jaw_balance()[7])
            seat.append(rotate(np.r_[jaw[3], -jaw[4:]], piece[:3] - jaw[:3]))
            height.append(piece[2])
    mass = world.body_mass_properties()[target]["mass_kg"]
    np.savez_compressed(args.out, force=force, seat=seat, height=height, mass=mass, dt=world.dt, close=close,
                        phase=phase[close:stop], cpu=time.thread_time() - clock)
    print(json.dumps(dict(name=args.name, mass_g=round(mass * 1e3, 2), dt=world.dt, lifted_mm=round((height[-1] - height[0]) * 1e3, 1), config=legophys.CONFIG)))


if __name__ == "__main__":
    main()
