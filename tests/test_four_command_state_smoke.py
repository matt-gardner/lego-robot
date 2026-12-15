import json
from pathlib import Path

import numpy as np
import pytest

from so101 import four_command_state_smoke as s
from so101.behavior_live_input import BehaviorInputError

UNION = Path("/mnt/dockyard/lego-robot-data/outputs/trainer-four-command-v1/union-inventory.json")


def public(phrase="grasp", value=.1):
    return {"joint_positions_rad": [[value]*6]*4, "joint_velocities_rad_s": [[0.]*6]*4,
            "previous_commands_rad": [[value]*6]*4,
            "command": {"phrase": phrase}, "RGB": None}


def test_label_states_image_free_plumbing_only():
    assert "IMAGE-FREE" in s.LABEL and "PLUMBING-ONLY" in s.LABEL


def test_features_use_only_public_numeric_fields_and_phrase(monkeypatch):
    monkeypatch.setattr(s, "validate_public_actor_payload", lambda p: None)
    x = s.features(public("push", .3))
    assert x.shape == (76,)
    assert list(x[-4:]) == [0, 0, 0, 1]
    assert np.allclose(x[:24], .3) and np.allclose(x[48:72], .3)


@pytest.mark.parametrize("key", ["body_poses_xyz_wxyz", "action_targets_rad", "state"])
def test_features_reject_any_private_or_target_field(key):
    p = public()
    p[key] = [1.]
    with pytest.raises(BehaviorInputError):
        s.features(p)


def test_seed102_checkpoint_folder_mapping_is_fixed():
    r = {"source_validation": "push102-segment003-checkpoint011", "world": "seed-102", "command": None}
    world, base, _ = s.resolve(r)
    assert world.name == "seed-102-segment003" and base.name == "command-001"
    r = {"source_validation": "grasp102-checkpoint008", "world": "seed-102", "command": None}
    assert s.resolve(r)[1].name == "command-002"


def test_synthetic_training_loss_decreases():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(64):
        x = rng.normal(size=76).astype(np.float32)
        rows.append((x, np.tile(x[:6], 50).astype(np.float32), "grasp", f"w/{i}"))
    out = s.train({"train": rows, "validation": rows[:8]}, steps=200)
    assert out["curve"][-1]["train_full_mse_normalized"] < .5 * out["curve"][0]["train_full_mse_normalized"]
    assert out["heldout_eval"]["rows"] == 8


@pytest.mark.skipif(not UNION.is_file(), reason="actual union inventory unavailable")
def test_actual_union_builds_with_original_splits_and_no_private_reads():
    data, ledger = s.build(UNION)
    assert len(ledger) == 30
    assert {r["phrase"] for r in ledger if r["split"] == "validation"} == {"view"}
    assert all(r.get("reason") for r in ledger if r["status"] != "success")
    assert {x[2] for x in data["validation"]} == {"view"}
    assert all(x[0].shape == (76,) and x[1].shape == (300,) for x in data["train"] + data["validation"])
