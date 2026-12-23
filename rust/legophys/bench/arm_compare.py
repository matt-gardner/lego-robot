"""Compare replays written by arm_replay.py against full-simulation replays of the same recordings.

    python arm_compare.py DATA BASE_DIR CANDIDATE_DIR [CANDIDATE_DIR ...]

Per recording: CPU ms per tick, largest joint difference, target and other-piece differences, how many pieces each run
moved, overlap, fastest piece, mechanical energy gained while the arm touches nothing, and the task outcome judged by
one rule for both runs (lifted and still held; within 5 mm of the goal and at rest; pushed distance; pile undisturbed).
"""
import json
import sys
from pathlib import Path

import numpy as np


def angle(a, b):
    return 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load(path):
    run = {k: v for k, v in np.load(path, allow_pickle=False).items()}
    run["report"] = json.loads(str(run["report"]))
    return run


def outcome(run, command, motion):
    target, phase, tick = command["target_index"], run["phase"], run["tick"]
    path = run["poses"][:, target, :3]
    speed = np.linalg.norm(run["velocities"][-1, target, :3])
    last = [i for i in range(1, len(tick)) if phase[tick[i] - 1] in ("hold", "transport")]
    lift = (path[last[0], 2] - path[0, 2]) * 1e3 if last else 0.
    kind = command["phrase"]
    others = np.delete(np.linalg.norm(run["poses"][-1, :, :3] - run["poses"][0, :, :3], axis=1) * 1e3, target)
    if kind == "grasp":
        held = (path[-1, 2] - path[0, 2]) * 1e3
        return held > 10, f"held {held:.1f} mm up"
    if kind in ("place", "pickup"):
        error = np.linalg.norm(path[-1, :2] - np.asarray(command["goal_xy"])) * 1e3
        return error < 5 and speed < 1e-3 and lift > 5, f"lift {lift:.1f}, goal error {error:.2f} mm"
    if kind == "push":
        # The recorder's own check: footprint centre within 8 mm of the goal, jaws still closed.
        first, last_pose = run["poses"][0][target], run["poses"][-1][target]
        # Older recordings lack the recorder's part centre; the body origin stands in, marked in the text.
        known = "recorder_result" in motion.files
        center = np.r_[json.loads(str(motion["recorder_result"]))["target_xy_m"], first[2]] if known else first[:3]
        center = last_pose[:3] + rotation(last_pose[3:]) @ (rotation(first[3:]).T @ (center - first[:3]))
        error = np.linalg.norm(center[:2] - np.asarray(command["goal_xy"])) * 1e3
        closed = run["joints"][-1, 5] < motion["requested_joint_targets_rad"][-1, 5] + .1
        return bool(error <= 8 and closed), f"push goal error {error:.1f} mm" + ("" if known else " (body origin)")
    return others.max() < 1, f"largest disturbance {others.max():.2f} mm"


def energy(run):
    """Kinetic plus potential energy of all pieces, microjoules (translation only)."""
    mass = run["masses"]
    v = np.linalg.norm(run["velocities"][:, :, :3], axis=2)
    return ((.5 * mass * v**2 + 9.81 * mass * run["poses"][:, :, 2]).sum(1)) * 1e6


def compare(base, run, command, motion):
    n = min(len(base["tick"]), len(run["tick"]))
    a, b = base["poses"][:n], run["poses"][:n]
    target = command["target_index"]
    gap = np.linalg.norm(a[:, :, :3] - b[:, :, :3], axis=2) * 1e3
    turn = np.degrees(angle(a[-1, :, 3:], b[-1, :, 3:]))
    others = np.delete(gap[-1], target)
    moved = [set(np.flatnonzero(np.linalg.norm(p[-1, :, :3] - p[0, :, :3], axis=1) > 1e-3)) for p in (a, b)]
    ok, text = outcome(run, command, motion)
    return {
        "ms": run["report"]["ms_per_tick"], "speedup": round(base["report"]["ms_per_tick"] / run["report"]["ms_per_tick"], 1),
        "joint_max_mrad": round(float(np.abs(base["joints"] - run["joints"]).max()) * 1e3, 2),
        "target_max_mm": round(float(gap[:, target].max()), 3), "target_final_mm": round(float(gap[-1, target]), 3),
        "target_final_deg": round(float(turn[target]), 2),
        "others_final_max_mm": round(float(others.max()), 3), "others_over_1mm": int((others > 1).sum()),
        "moved_base": len(moved[0]), "moved_run": len(moved[1]), "moved_both": len(moved[0] & moved[1]),
        "overlap_mm": round(float(run["depths"].max()) * 1e3, 3),
        "fastest_m_s": round(float(np.linalg.norm(run["velocities"][:, :, :3], axis=2).max()), 3),
        "energy_end_uJ": round(float(energy(run)[-1] - energy(run)[0]), 1), "ok": bool(ok), "outcome": text,
        "active": run["report"].get("active", {}).get("active_mean"),
    }


def main():
    data, base_dir, *others = map(Path, sys.argv[1:])
    for path in sorted(base_dir.glob("s*.npz"), key=lambda p: (int(p.stem.split("_")[0][1:]), p.stem)):
        base = load(path)
        folder = data / "trajectories" / base["report"]["name"]
        motion = np.load(folder / "motion.npz", allow_pickle=False)
        command = base["report"]["command"]
        ok, text = outcome(base, command, motion)
        line = {"ms": base["report"]["ms_per_tick"], "overlap_mm": round(float(base["depths"].max()) * 1e3, 3),
                "fastest_m_s": round(float(np.linalg.norm(base["velocities"][:, :, :3], axis=2).max()), 3),
                "energy_end_uJ": round(float(energy(base)[-1] - energy(base)[0]), 1), "ok": bool(ok), "outcome": text}
        if "tick_joint_positions_rad" in motion.files:
            recorded = motion["tick_joint_positions_rad"][:len(base["joints"])]
            line["joint_vs_recording_mrad"] = float(np.abs(recorded - base["joints"]).max() * 1e3)
        print(path.stem, "FULL", json.dumps(line))
        for directory in others:
            if (directory / path.name).exists():
                print(" " * len(path.stem), directory.name, json.dumps(compare(base, load(directory / path.name), command, motion)))


if __name__ == "__main__":
    main()
