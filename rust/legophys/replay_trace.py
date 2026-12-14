"""Settle and replay a real accepted approach/closure window, without feedback."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from mjcf_scene import load


def relative(frame, xyz):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, np.asarray(frame[3:]))
    return matrix.reshape(3, 3).T @ (xyz - frame[:3])


def replay(trace_path):
    trace = json.loads(trace_path.read_text())
    if not trace.get("accepted"):
        raise ValueError("expected an admitted trace")
    collection = trace_path.parents[2]
    family = collection / "families" / Path(trace["entry"]["root"]).name
    xml = family / "model.xml"
    if hashlib.sha256(xml.read_bytes()).hexdigest() != trace["entry"]["files_sha256"]["model.xml"]:
        raise ValueError("scene and trace model hashes differ")
    rows = trace["rows"]
    start = rows[0]["pre_qpos"]
    state = json.loads((family / "integration_state.json").read_text())
    np.testing.assert_array_equal(start[6:], state["qpos"][6:])
    world, names, radii, dt = load(xml, collection.parents[1] / "assets/robot-model/assets", start)
    name = trace["parent_task_id"].split(":")[-2]
    target = names.index(name)
    ticks = round(1 / trace["fps"] / dt)
    assert abs(ticks * dt * trace["fps"] - 1) < 1e-9
    initial = np.array(world.poses())[:, :3]
    digest = hashlib.sha256()
    settle_start = perf_counter()
    quiet = 0
    peak = 0
    for k in range(100):
        peak = max(peak, world.step(round(0.1 / dt)))
        speed = np.asarray(world.speeds())
        quiet = quiet + 1 if max(speed[:, 0] + speed[:, 1] * radii) < 0.0005 else 0
        if quiet >= 5:
            break
    if quiet < 5:
        raise RuntimeError(f"did not settle after 10s; max speed {max(speed[:,0]+speed[:,1]*radii)}")
    settled = np.array(world.poses())[:, :3]
    profile = np.asarray(world.profile())
    before = perf_counter()
    stable = longest = bilateral = 0
    max_move = max_error = 0.
    grip = slip = None
    final_forces = None
    for row in rows:
        world.control(row["goal_radians"])
        peak = max(peak, world.step(ticks))
        poses = np.asarray(world.poses())
        joints = np.asarray(world.joints())
        digest.update(poses.tobytes())
        digest.update(joints.tobytes())
        max_error = max(max_error, max(abs(joints - row["post_qpos"][:6])))
        xyz = poses[target, :3]
        max_move = max(max_move, np.linalg.norm(xyz - initial[target]))
        forces = world.jaw_loads(target + 1)
        final_forces = forces
        linear, spin = world.speeds()[target]
        held = min(forces) > 1e-5
        stable = stable + 1 if held and linear + radii[target] * spin < 0.03 else 0
        longest = max(longest, stable)
        if held:
            bilateral += 1
            current = relative(world.arm_poses()[4], xyz)
            if grip is None:
                grip = current
            slip = max(slip or 0., np.linalg.norm(current - grip))
    end = perf_counter()
    timings = np.asarray(world.profile()) - profile
    labels = ["broad_setup", "pile_narrow_rows", "arm_prepare", "solver",
              "joint_projection", "arm_geometry_projection", "integration_pile_projection"]
    return dict(scene=family.name, pieces=len(names), target=name, frames=len(rows),
                settle_s=(k + 1) * 0.1, settle_wall_s=before - settle_start,
                max_settle_move_mm=1000 * np.linalg.norm(settled - initial, axis=1).max(),
                replay_s=ticks * dt * len(rows), replay_wall_s=end - before,
                success=stable >= trace["acceptance"]["required_frames"],
                peak_arm_mm=1000 * world.arm_depth(), peak_pile_mm=1000 * peak,
                bilateral_frames=bilateral, longest_stable=longest, terminal_stable=stable,
                final_forces_n=final_forces, max_target_move_mm=1000 * max_move,
                slip_mm=None if slip is None else 1000 * slip,
                max_joint_error_rad=max_error, digest=digest.hexdigest(),
                profile_s=dict(zip(labels,timings.tolist(),strict=True)),
                jaw_balance=world.jaw_balance())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    result = replay(args.trace.resolve())
    print(json.dumps(result), flush=True)
    if args.repeat:
        other = replay(args.trace.resolve())
        assert result["digest"] == other["digest"]
        print("Identical frame poses and joint states")
