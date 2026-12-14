"""CPU-only audit of existing Rust-loop logs; never reruns inference or training.

Older logs retain bounded actions + scalar maximum correction, not raw predictions.
Only infer the raw gripper when every arm joint is strictly interior and only
one gripper boundary can explain the correction. Mark this inference explicitly.
New logs retain exact normalized and denormalized policy predictions directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from so101.cloud_checkpoint import atomic_json
from train_rust_online import load_scene


def audit(log, trace, sim):
    low, high = sim.encode(sim.limits[:, 0]), sim.encode(sim.limits[:, 1])
    mean, std = np.asarray(log["normalization"]["action_mean"]), np.asarray(log["normalization"]["action_std"])
    expert = np.asarray([sim.encode(np.asarray(r["goal_radians"])) for r in trace["rows"]])
    expert_errors = [np.max(np.abs(sim.decode(sim.encode(np.asarray(r["goal_radians"]))) - r["goal_radians"]))
                     for r in trace["rows"]]
    result = {"kind": "existing-log-cpu-action-unit-audit", "no_new_rollout_or_training": True,
              "joint_names": [sim.model.joint(i).name for i in range(6)],
              "encoded_units": ["degree"]*5+["gripper_percent"], "rust_control_units": ["absolute_radian"]*6,
              "encoded_limits": {"low": low.tolist(), "high": high.tolist()},
              "action_normalization": {"mean": mean.tolist(), "std": std.tolist()},
              "scripted_fixture": {"qualification": "unqualified temporal command fixture, NOT accepted expert",
                   "encoded_min": expert.min(0).tolist(), "encoded_max": expert.max(0).tolist(),
                   "normalized_min": ((expert-mean)/std).min(0).tolist(),
                   "normalized_max": ((expert-mean)/std).max(0).tolist(),
                   "max_encode_decode_error_rad": float(max(expert_errors)),
                   "out_of_limit_commands": int(((expert < low-1e-4) | (expert > high+1e-4)).any(1).sum())},
              "episodes": []}
    for episode in log["episodes"]:
        transitions = []
        for i, t in enumerate(episode["transitions"]):
            bounded = np.asarray(t["executed_action"])
            rad = np.asarray(t["joint_targets_rad"])
            np.testing.assert_allclose(sim.decode(bounded), rad, atol=2e-7, rtol=0)
            if ((bounded[:5] <= low[:5]+1e-4) | (bounded[:5] >= high[:5]-1e-4)).any():
                raise ValueError("Old scalar correction cannot disambiguate arm-boundary clipping")
            pre, post = episode["observations"][i:i+2]
            np.testing.assert_array_equal(sim.encode(np.asarray(pre["qpos"][:6])), pre["state"])
            np.testing.assert_array_equal(sim.encode(np.asarray(post["qpos"][:6])), post["state"])
            inferred = "raw_policy_action_encoded" not in t
            if not inferred:
                raw = np.asarray(t["raw_policy_action_encoded"])
            else:
                raw = bounded.copy()
                if t["boundary_correction"] > 0:
                    if abs(bounded[5]-high[5]) < 1e-4:
                        raw[5] += t["boundary_correction"]
                    elif abs(bounded[5]-low[5]) < 1e-4:
                        raw[5] -= t["boundary_correction"]
                    else:
                        raise ValueError("Old scalar correction cannot be reconstructed")
            transitions.append({"pre_tick": t["pre_tick"], "post_tick": t["post_tick"],
                "raw_encoded": raw.tolist(), "normalized_from_raw": ((raw-mean)/std).tolist(),
                "raw_inferred_from_legacy_summary": inferred,
                "inference_limit": "gripper from signed boundary+max correction; arm raw approx stored roundtrip float32" if inferred else None,
                "bounded_encoded": bounded.tolist(), "joint_targets_rad": rad.tolist(),
                "per_joint_clip_encoded": (raw-bounded).tolist(),
                "measured_pre_encoded": pre["state"], "measured_post_encoded": post["state"],
                "measured_pre_joints_rad": pre["qpos"][:6], "measured_post_joints_rad": post["qpos"][:6]})
        raw = np.asarray([t["raw_encoded"] for t in transitions])
        clip = np.asarray([t["per_joint_clip_encoded"] for t in transitions])
        result["episodes"].append({"split": episode["split"], "transitions": transitions,
            "raw_encoded_min": raw.min(0).tolist(), "raw_encoded_max": raw.max(0).tolist(),
            "normalized_min": ((raw-mean)/std).min(0).tolist(), "normalized_max": ((raw-mean)/std).max(0).tolist(),
            "clip_counts": (np.abs(clip)>1e-4).sum(0).tolist(),
            "max_abs_clip_encoded": np.abs(clip).max(0).tolist(),
            "action_state_unit_parity": True})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo stepping forbidden")):
        trace, _, sim, _, _, _ = load_scene(args.trace, args.data_root)
        result = audit(json.loads(args.log.read_text()), trace, sim)
        atomic_json(args.output, result)
        sim.close()
    print(json.dumps({"scripted_fixture": result["scripted_fixture"], "episodes": [
        {k:v for k,v in e.items() if k != "transitions"} for e in result["episodes"]]}, indent=2))
