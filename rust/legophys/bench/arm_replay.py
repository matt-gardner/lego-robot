"""Replay a stored recording's applied joint targets on the installed engine and time it.

    python arm_replay.py DATA pile_1109/traj_1e3aca4ff416b4e91451 OUT.npz [--stop TICK] [--every 10]

The world is built exactly as the recorder built it: robot file with the recorded walls appended to its fixed
geometry, then every catalog part at the recorded row-0 pose with zero velocity. Physics switches come from the
environment (LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1 is what recordings use). Times are CPU seconds of the
stepping thread, so other processes waiting for the same cores do not count. With LEGOPHYS_PROFILE_NARROW=1 the
per-stage seconds of every phase are stored too (the timers themselves cost a few percent).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import legophys
import numpy as np
from so101.pile_state import load_pile


def build(data, name, jitter=0, split=1):
    """World, recording and motion; `jitter` > 0 slides the whole pile by a seeded offset of at most 0.05 mm;
    `split` divides the recorded tick."""
    shift = np.zeros(3)
    if jitter:
        shift[:2] = np.random.default_rng(jitter).uniform(-5e-5, 5e-5, 2)
    folder = Path(data) / "trajectories" / name
    doc = json.loads((folder / "trajectory.json").read_text())
    motion = np.load(folder / "motion.npz", allow_pickle=False)
    pile = load_pile(Path(data) / "piles" / doc["pile_id"])
    robot = json.loads((Path(data) / "robot" / f"robot-{doc['robot_sha256']}.json").read_text())
    scene = robot["description"]
    scene["dt"] = doc["control_dt_s"] / split
    for box in doc["static_boxes"]:
        center, half = box[0], box[1]
        quat = box[2] if len(box) > 2 else [1., 0., 0., 0.]
        scene["fixed"].append({"kind": "box", "pose": {"quat": quat, "xyz": center}, "size": half, "vertices": []})
    world = legophys.World.from_compiled(robot["mjcf_source"], json.dumps(scene, allow_nan=False))
    for raw, pose in zip(pile.part_bytes, motion["body_poses_xyz_wxyz"][0], strict=True):
        world.add_catalog_part(raw.decode(), (pose[:3] + shift).tolist(), pose[3:].tolist())
    return world, doc, motion


def controls(world, motion):
    """Applied targets; older recordings kept only the request, from which the recorder's gravity offset follows."""
    if "applied_joint_targets_rad" in motion.files:
        return motion["applied_joint_targets_rad"], "applied"
    out = motion["requested_joint_targets_rad"].copy()
    for row in out:
        torque, kp = world.arm_gravity_torque(row.tolist())
        row[:5] += np.asarray(torque[:5]) / kp
    return out, "requested+gravity"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("name")
    parser.add_argument("out")
    parser.add_argument("--stop", type=int)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--jitter", type=int, default=0, help="seed of a sub-0.05 mm shift of the whole pile")
    args = parser.parse_args()
    world, doc, motion = build(args.data, args.name, args.jitter)
    goals, source = controls(world, motion)
    goals = goals[:args.stop]
    phase = motion["tick_phase"][:len(goals)]
    seconds = np.zeros(len(goals))
    joints = np.zeros((len(goals) + 1, 6))
    joints[0] = world.joints()
    poses, velocities, contacts, arm_contacts, depths = [world.poses()], [world.velocities()], [], [], [0.]
    native = [0]
    stages = {}
    profiling = bool(world.narrow_profile(reset=True).get("enabled", False))
    for i, goal in enumerate(goals):
        world.control(goal.tolist())
        start = time.thread_time()
        world.step(1)
        seconds[i] = time.thread_time() - start
        joints[i + 1] = world.joints()
        if (i + 1) % args.every == 0 or i + 1 == len(goals):
            native.append(i + 1)
            poses.append(world.poses())
            velocities.append(world.velocities())
            depths.append(max([-gap for _, _, gap in world.contacts()], default=0.))
            arm_contacts.append(json.dumps(world.arm_contacts()))
        if profiling and (i + 1 == len(goals) or phase[i + 1] != phase[i]):
            stages.setdefault(str(phase[i]), []).append(world.narrow_profile(reset=True))
    masses = [b.get("mass_kg") for b in world.body_mass_properties()]
    mean = {p: round(float(seconds[phase == p].mean()) * 1e3, 3) for p in dict.fromkeys(phase.tolist())}
    report = {
        "name": args.name, "command": doc["command"], "bodies": len(poses[0]), "ticks": len(goals), "dt": world.dt,
        "controls": source, "config": legophys.CONFIG,
        "native": hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()[:8],
        "ms_per_tick": round(float(seconds.mean()) * 1e3, 3), "ms_p95": round(float(np.quantile(seconds, .95)) * 1e3, 3),
        "realtime": round(world.dt / float(seconds.mean()), 4), "phase_ms": mean,
    }
    if hasattr(world, "active_stats"):
        report["active"] = world.active_stats()
    np.savez_compressed(
        args.out, report=json.dumps(report), seconds=seconds, joints=joints, tick=native, poses=np.asarray(poses),
        velocities=np.asarray(velocities), depths=depths, arm_contacts=arm_contacts, phase=phase,
        stages=json.dumps(stages, default=str), masses=np.asarray(masses, dtype=float))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
