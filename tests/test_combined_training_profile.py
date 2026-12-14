"""Critical-path summaries must exclude warmup/eval/proofs and nested duplication."""
import copy

import pytest

from so101.combined_training_profile import summarize, compare


def log(mode="baseline"):
    steps = [{"online_decisions": n, "step_seconds": .3, "data_seconds": .1, "forward_seconds": .1,
              "backward_seconds": .05, "optimizer_seconds": .05, "render_seconds": .08,
              "input_profile": {"image_transfer_seconds": .001}} for n in (2, 4)]
    transition = {"total_decision_seconds": .5, "physics_seconds": .2, "policy_seconds": .1}
    events = [{"decision": i, "stage": stage, "wall_s": cost} for i in range(1, 5)
              for stage, cost in (("actual_policy_action_sampling", .1), ("nested_child", .08))]
    return {"status": "completed", "steps": steps, "total_seconds": 50., "startup_seconds": 5.,
        "profile_config": {"mode": mode, "quality": "64spp320x240wrist", "batch": 2, "history": 4,
                           "serial": True, "native_version": "0.4.0"},
        "episodes": [{"split": "train", "transitions": [copy.deepcopy(transition) for _ in range(4)],
                      "reset_replay_seconds": 10.}],
        "combined_profile": {"events": events, "native_profiles": [{"native_stage_delta_s": {"pile_narrow_rows": .15}}]*4,
                             "memory": [{"mps_driver_allocated_bytes": 100}], "queues": {"worker_queue_seconds": 0}},
        "parameters": {"trainable": 123, "frozen": 45}}


def test_nonoverlapping_core_excludes_nested_events_warmup_and_reset_proofs():
    result = summarize(log())
    assert result["measured_train_decisions"] == 2
    assert result["measured_sft_updates"] == 1
    assert result["production_core_s"] == pytest.approx(1.3)
    assert result["amortized_core_s_per_decision"] == pytest.approx(.65)
    assert result["reset_replay_validation_s"] == 10
    assert result["whole_instrumented_program_s"] == 50
    assert result["native_step_components_s"]["pile_narrow_rows"]["sum_s"] == .3
    assert result["actual_policy_sampling_s"]["sum_s"] == .2


def test_comparison_rejects_quality_or_trainable_policy_change():
    base, candidate = summarize(log()), summarize(log("actions-only"))
    assert compare([base], [candidate])["observed_mean_core_wall_reduction_fraction"] == 0
    candidate["quality"]["quality"] = "16spp"
    with pytest.raises(ValueError, match="not a controlled comparison"):
        compare([base], [candidate])
    candidate = summarize(log("actions-only")); candidate["parameters"]["trainable"] = 1
    with pytest.raises(ValueError, match="not a controlled comparison"):
        compare([base], [candidate])


def test_empty_hashes_are_not_matching_weight_evidence_when_one_run_has_fingerprints():
    base, candidate = summarize(log()), summarize(log("actions-only"))
    base["initial_parameter_sha256"] = {"action": "a"*64}
    with pytest.raises(ValueError, match="Missing or mismatched nonempty"):
        compare([base], [candidate])
    candidate["initial_parameter_sha256"] = dict(base["initial_parameter_sha256"])
    candidate["renderer_inputs"] = [{"seed": 42}]
    with pytest.raises(ValueError, match="renderer_inputs"):
        compare([base], [candidate])


def test_failed_or_insufficient_populations_are_not_successful_profiles():
    failed = log(); failed["status"] = "error"
    with pytest.raises(ValueError, match="completed"):
        summarize(failed)
    with pytest.raises(ValueError, match="No measured"):
        summarize(log(), warmup_decisions=4)
