"""Informational domain audit never refits on held-out data or grants admission."""
import copy

import numpy as np
import pytest

from so101.rust_training_domain import fit_train_normalization, domain_report

NAMES = [f"joint{i}" for i in range(6)]


def rows(offset=0.):
    return [{"state": [offset+i]*6, "action": [5., i, i*2., i*3., -12., i*10.]}
            for i in range(4)]


def test_constant_train_joints_and_heldout_pose_gap_are_visible_without_rescaling():
    train, val = rows(), rows()
    for row in val:
        row["action"][0] = -10.
        row["action"][4] = -23.
    normalization = fit_train_normalization(train)
    unchanged = copy.deepcopy(normalization)
    result = domain_report(train, val, normalization, joint_names=NAMES)
    assert normalization == unchanged
    assert result["normalization_exact_train_only"]
    assert result["admission_or_readiness_gate"] is False
    assert result["changes_to_normalization_or_training"] is False
    action = result["domains"]["action"]
    assert action["train_constant_columns"] == [True, False, False, False, True, False]
    assert action["validation_outside_train_range_fraction"] == [1, 0, 0, 0, 1, 0]
    np.testing.assert_array_equal(np.asarray(action["validation_max_abs_z"])[[0, 4]], [15, 11])
    assert result["encoded_units"][-1] == "gripper_percent"


def test_validation_contaminated_scaling_refused_instead_of_silently_refitted():
    train, val = rows(), rows(100.)
    contaminated = fit_train_normalization(train+val)
    with pytest.raises(ValueError, match="exact TRAIN-only fit"):
        domain_report(train, val, contaminated, joint_names=NAMES)


def test_valid_train_fit_matches_production_and_excludes_terminal_post_only_state():
    from so101.control_model.rust_hold_input import training_normalization
    valid = rows()
    terminal = {"state": [1e6]*6, "action": [1e6]*6}
    assert fit_train_normalization(valid) == training_normalization(valid+[terminal])
    assert fit_train_normalization(valid) != fit_train_normalization(valid+[terminal])


@pytest.mark.parametrize("bad", [[], [{"state": [float("nan")]*6, "action": [0.]*6}],
                                  [{"state": [0.]*5, "action": [0.]*6}]])
def test_empty_nonfinite_and_mapped_dimension_errors_fail(bad):
    with pytest.raises(ValueError, match="finite six-joint"):
        fit_train_normalization(bad)


def test_explicit_joint_mapping_required():
    with pytest.raises(ValueError, match="unique six-joint"):
        domain_report(rows(), rows(), fit_train_normalization(rows()), joint_names=["same"]*6)
