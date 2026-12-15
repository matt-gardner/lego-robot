"""IMAGE-FREE PLUMBING-ONLY closed-loop smoke on the collector's pinned legophys 0.4.

Runs the state-only smoke MLP in control from recorded start states, records
rows in the collector's exact frame format (same per-tick diagnostics and unsafe
halts as rust_camera_teacher.act), and scores them with the collector's original
completion() rubric. No LM inspects images, so fresh_lm_terminal_image_confirmed
is None (unresolved) by construction: nothing here can be a success claim.
Not a demonstration, not admission, not controller quality. mj_step forbidden.

Run with the collector venv/source: /workspace/lego-data-scale (a03742c, 0.4.0).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

COLLECTOR_SRC = Path("/workspace/lego-data-scale/src")
sys.path.insert(0, str(COLLECTOR_SRC))
import mujoco as mj  # noqa: E402
import legophys  # noqa: E402
import legophys._native  # noqa: E402
from so101.rust_demonstrations import capture_state, diagnostics, relative_position, relative_quaternion  # noqa: E402
from so101 import rust_behavior_collection as rbc  # noqa: E402

LABEL = "IMAGE-FREE PLUMBING-ONLY closed-loop smoke; not a demonstration, not admission, not controller quality"
ROOT = Path("/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2")
NATIVE_04 = "a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177"
PHRASES = ("view", "grasp", "place", "push")
REPLAN = 10


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Policy:
    def __init__(self, npz):
        w = np.load(npz)
        self.layers = [(w["w0"], w["b0"]), (w["w2"], w["b2"]), (w["w4"], w["b4"])]
        self.mx, self.sx, self.my, self.sy = w["mx"], w["sx"], w["my"], w["sy"]

    def __call__(self, q, dq, prev, phrase):
        x = np.concatenate([np.ravel(q), np.ravel(dq), np.ravel(prev), [float(phrase == p) for p in PHRASES]])
        h = (x - self.mx) / self.sx
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < 2:
                h = np.maximum(h, 0)
        return (h * self.sy + self.my).reshape(50, 6)


def command_rows(world_dir, folder):
    q = json.loads((folder / "qualification.json").read_text())
    rows = []
    for info in q["source_frames"]:
        p = world_dir / info["path"]
        assert sha(p) == info["sha256"]
        rows.extend(json.loads(l) for l in p.read_text().splitlines())
    return rows


def run_start(policy, world_dir, folder, start, observer_ok):
    scene = json.loads((world_dir / "scene.json").read_text())
    record = json.loads((folder / "command.json").read_text())
    phrase = record["command"]["phrase"]
    rows_src = command_rows(world_dir, folder)
    first = rows_src[start]
    if first["index"] != 0:
        raise ValueError("start must be a decision boundary")
    d = first["decision_id"]
    snap = world_dir / ("initial.snapshot04" if d == 1 else f"decision-{d-1:03d}/after.snapshot04")
    world = legophys.World.restore(snap.read_bytes())
    restored_exact = capture_state(world) == first["pre"]
    out = {"world": world_dir.name, "command": folder.name, "phrase": phrase, "split": scene["frozen_family_split"],
           "start_source_row": start, "start_snapshot": str(snap), "start_snapshot_sha256": sha(snap),
           "restored_state_exact": restored_exact, "label": LABEL}
    if not restored_exact:
        out.update(status="not_run_start_state_mismatch")
        return out
    model = mj.MjModel.from_xml_path(scene["scene_xml_path"])
    data = mj.MjData(model)
    observer = None
    if observer_ok and scene.get("collection_contract") == "rust-lm-behavior-trajectories-v2":
        from so101.rust_release_observer import ReleaseObserver
        observer = ReleaseObserver(model, data, scene["mapping"], scene["target_body_name"])
    hist_q = [rows_src[start - k]["pre"]["joint_positions_rad"] for k in (3, 2, 1, 0)]
    hist_dq = [rows_src[start - k]["pre"]["joint_velocities_rad_s"] for k in (3, 2, 1, 0)]
    hist_cmd = [rows_src[start - k]["action"]["joint_targets_rad"] for k in (4, 3, 2, 1)]
    horizon = len(rows_src) - start
    ticks = round(.1 / world.dt)
    rows, status, plan = [], "completed", None
    target = scene["mapping"]["body_ids"].index(scene["target_body_id"])
    for step in range(horizon):
        if step % REPLAN == 0:
            plan = policy(hist_q, hist_dq, hist_cmd, phrase)
        command = plan[step % REPLAN]
        pre = capture_state(world)
        world.control(command.tolist())
        evidence, peak, static = [], 0., 0.
        for _ in range(ticks):
            world.step(1)
            diag = diagnostics(world, scene["target_body_id"])
            body, arm = world.poses()[target], world.arm_poses()[4]
            evidence.append({"tick": world.tick, "native_command_input_rad": command.tolist(),
                             "target_body_id": scene["target_body_id"], "relative_position_m": relative_position(body, arm),
                             "relative_quaternion_wxyz": relative_quaternion(body, arm), "jaw_loads_n": diag["jaw_loads_n"],
                             "target_z_m": body[2], "max_overlap_m": diag["max_overlap_m"],
                             "max_static_overlap_m": diag["max_static_overlap_m"]})
            if observer is not None:
                evidence[-1]["release_geometry"] = observer.measure(capture_state(world))
            peak, static = max(peak, diag["max_overlap_m"]), max(static, diag["max_static_overlap_m"])
            if peak > .001 or static > .0003:
                status = "halted_unsafe"
                break
        diag.update(tick_evidence=evidence, all_native_ticks_checked=True, native_ticks_checked=len(evidence),
                    substep_max_overlap_m=peak, substep_max_static_overlap_m=static)
        post = capture_state(world)
        rows.append({"index": step, "phase": "smoke_policy_ENGINE_PLUMBING", "dt_s": world.dt, "pre": pre,
                     "action": {"kind": "joint_position_target", "units": "radian",
                                "joint_targets_rad": command.tolist(), "ticks": len(evidence)},
                     "post": post, "diagnostics": diag})
        hist_q = hist_q[1:] + [post["joint_positions_rad"]]
        hist_dq = hist_dq[1:] + [post["joint_velocities_rad_s"]]
        hist_cmd = hist_cmd[1:] + [command.tolist()]
        if status != "completed":
            break
    measurements = rbc.geometry_measurements(None, rows, scene, record["command"])
    graded = rbc.completion(phrase, rows, measurements, record.get("destination_world_m"),
                            visually_confirmed=None, view_goal=record.get("view_goal"))
    out.update(status=status, horizon_rows=horizon, executed_rows=len(rows), release_observer=observer is not None,
               grade=graded, final_target_xyz_m=measurements["positions_m"][-1],
               initial_target_xyz_m=measurements["positions_m"][0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--starts", type=Path, required=True, help="JSON list of {world, command, start}")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    native = sha(legophys._native.__file__)
    if legophys.__version__ != "0.4.0" or native != NATIVE_04:
        raise SystemExit("requires the collector's pinned legophys 0.4.0")
    policy = Policy(a.weights)
    results = []
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden")):
        for s in json.loads(a.starts.read_text()):
            try:
                r = run_start(policy, ROOT / s["world"], ROOT / s["world"] / s["command"], s["start"], True)
            except Exception as e:  # recorded as failure, never dropped
                r = {**s, "status": "error", "error": repr(e), "label": LABEL}
            results.append(r)
            print(json.dumps({k: r.get(k) for k in ("world", "command", "phrase", "split", "status", "executed_rows")}
                             | {"grade": (r.get("grade") or {}).get("status"),
                                "false": [k for k, v in ((r.get("grade") or {}).get("checks") or {}).items() if v is False]}),
                  flush=True)
    a.output.write_text(json.dumps({"schema": "closed-loop-smoke-ENGINE-PLUMBING-v1", "label": LABEL,
        "engine": {"version": legophys.__version__, "native_sha256": native},
        "weights": {"path": str(a.weights), "sha256": sha(a.weights)}, "replan_rows": REPLAN,
        "lm_terminal_image_confirmation": "none (no LM); rubric check is None => best possible status is unresolved",
        "admitted": False, "controller_quality_claim": False, "results": results}, indent=1))


if __name__ == "__main__":
    main()
