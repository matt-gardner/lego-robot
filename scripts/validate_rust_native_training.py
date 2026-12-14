"""CPU-only native0.4 adoption in the online adapter; no policy/render/optimizer.

Fresh same-build world/snapshot, absolute-radian commands, exact reset/grade/FK
parity, and the separately verified exact cold-source regression. Never migrates
02/03 snapshots or promotes old physical qualification to a new engine.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import subprocess
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco as mj
import numpy as np

from so101.control_model.live_rust_input import map_rust_state
from so101.control_model.rust_online import RustOnlineLoop, runtime_identity
from so101.robot_sim import BeamSimulation
from so101.rust_state_dataset import digest, load_json


SOURCE_COMMIT = "bd056ee321babcdf843e123fe4191717308f8e8b"


def run(args):
    import legophys
    from legophys.mjcf_scene import load
    if legophys.__version__ != "0.4.0":
        raise ValueError("Explicit isolated legophys0.4.0 required; no implicit upgrade")
    commit = subprocess.check_output(["git", "-C", str(args.engine_source), "rev-parse", "HEAD"], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Native build source differs from the published pinned0.4 adoption commit")
    identity = runtime_identity()
    cold = load_json(args.source_contact_report)
    if cold["native_sha256"] != identity["native_sha256"]:
        raise ValueError("Cold-source regression used a different native binary")
    first = cold["fresh_native_first_step"]
    assert first["peak_solve_depth_m"] < 3e-5
    assert any(row[:2] == [0, 1] and abs(row[2]+4.107582e-6) < 1e-10 for row in first["cached_static_target"])
    assert [0, 1, "f64-static-face-clipping"] in first["solver_methods"]
    source = load_json(args.trace)
    xml = args.trace.parents[2]/"families"/Path(source["entry"]["root"]).name/"model.xml"
    if digest(xml) != source["entry"]["files_sha256"]["model.xml"]:
        raise ValueError("Nonlearning canonical scene hash changed")
    assets = args.data_root/"lego-canonical/piles/assets/robot-model/assets"
    world, names, _, dt = load(xml, assets, source["rows"][0]["pre_qpos"])
    tree = ET.parse(xml); tree.find("compiler").set("meshdir", str(assets))
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    sim = BeamSimulation(model=model, render=False, object_names=tuple(names), distractor_names=())
    assert sim.renderer is None
    target = source["parent_task_id"].split(":")[-2]
    ticks = round(1/source["fps"]/dt)
    loop = RustOnlineLoop(world, sim, names, None, ticks, target, source["fps"])
    assert loop.initial_snapshot.startswith(b"LEGOPHYS\x00\x04")
    old_rejections = []
    for path in args.older_snapshot:
        payload = path.read_bytes()
        if payload[:10] not in (b"LEGOPHYS\x00\x02", b"LEGOPHYS\x00\x03"):
            raise ValueError("Version-boundary test requires an actual old02/03 snapshot")
        before = world.save()
        for operation in (legophys.World.restore, world.reset):
            try:
                operation(payload)
            except ValueError:
                pass
            else:
                raise AssertionError("Old snapshot accepted by04")
            assert world.save() == before
        old_rejections.append({"path": str(path), "sha256": digest(path),
                               "format_hex": payload[:10].hex(), "restore_and_reset_rejected_fail_atomically": True})
    loop.observe_state()
    try:
        loop.image()
    except RuntimeError:
        pass
    else:
        raise AssertionError("State-only check silently supplied fabricated/stale policy RGB")
    for row in source["rows"][:3]:
        encoded = sim.encode(np.asarray(row["goal_radians"]))
        transition = loop.advance(encoded)
        state = loop.observe_state()
        assert np.isfinite(state["qpos"]).all()
        assert transition["post_tick"]-transition["pre_tick"] == ticks
        assert "image_u8_sha256" not in state
    parity = loop.verify_reset_replay()
    assert len(loop.transitions) == 3 and world.tick == 3*ticks
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"fresh04.initial.snapshot").write_bytes(loop.initial_snapshot)
    result = {"plain_english_result": "Native0.4 online adapter CPU reset/action/FK/grading parity passed; no learning or general physics certification",
              "scope": "three bounded nonlearning canonical command transitions, not a model rollout",
              "benchmark_only": True, "admitted": False, "source_commit": commit,
              "runtime": {**identity, "machine": platform.machine(), "native_path": importlib.import_module("legophys._native").__file__},
              "wheel_sha256": digest(args.wheel), "snapshot_version": "04",
              "snapshot_sha256": hashlib.sha256(loop.initial_snapshot).hexdigest(),
              "fresh_world": True, "snapshot_migration": False,
              "actual_old_snapshot_refusals": old_rejections,
              "state_observations": loop.observations, "transitions": loop.transitions,
              "reset_parity": parity, "physics_dt_s": dt, "ticks_per_action": ticks,
              "source_trace_sha256": digest(args.trace), "source_xml_sha256": digest(xml),
              "cold_regression_report_sha256": digest(args.source_contact_report),
              "cold_regression_target_depth_m": -first["cached_static_target"][0][2],
              "cold_regression_first_step_peak_m": first["peak_solve_depth_m"],
              "renderers_created": 0, "policy_forwards": 0, "optimizer_updates": 0,
              "limitations": ["static-box face/convex source repair only; unsupported curved/edge/hollow/arm paths remain",
                              "no old02/03 episode requalification or snapshot migration", "no grasp/control learning claim"]}
    (args.output/"adapter-validation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({key:result[key] for key in ("plain_english_result", "runtime", "reset_parity", "snapshot_sha256",
                                                   "cold_regression_target_depth_m", "cold_regression_first_step_peak_m")}, indent=2))
    sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-source", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-contact-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--older-snapshot", type=Path, action="append", default=[])
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden in native adapter adoption")):
        run(parser.parse_args())
