"""Summarize actual combined profiles without summing nested/inclusive stages."""
from __future__ import annotations

from collections import defaultdict
import statistics


def _stats(values):
    return {"count": len(values), "sum_s": sum(values), "mean_s": statistics.mean(values) if values else None,
            "median_s": statistics.median(values) if values else None,
            "min_s": min(values) if values else None, "max_s": max(values) if values else None}


def summarize(log, *, warmup_decisions=2):
    if log["status"] != "completed":
        raise ValueError("Only completed actual combined runs can be compared")
    episode, = [e for e in log["episodes"] if e["split"] == "train"]
    transitions = episode["transitions"]
    count = len(transitions)
    selected = transitions[warmup_decisions:]
    if not selected:
        raise ValueError("No measured decisions after warmup")
    steps = [step for step in log["steps"] if step["online_decisions"] > warmup_decisions]
    profile = log["combined_profile"]
    events = [e for e in profile["events"] if warmup_decisions < e["decision"] <= count]
    sampling = [e["wall_s"] for e in events if e["stage"] == "actual_policy_action_sampling"]
    # total_decision_seconds ends BEFORE optimizer work; the complete optimizer
    # step_seconds includes its own data+forward+backward+AdamW exactly once.
    core = sum(t["total_decision_seconds"] for t in selected) + sum(s["step_seconds"] for s in steps)
    native = profile["native_profiles"][:count][warmup_decisions:]
    native_parts = defaultdict(list)
    for row in native:
        for name, value in (row.get("native_stage_delta_s") or {}).items(): native_parts[name].append(value)
    gpu = defaultdict(list)
    for row in profile.get("sampler_gpu_stages", []):
        if warmup_decisions < row["decision"] <= count: gpu[row["stage"]].append(row["gpu_elapsed_s"])
    sft = {}
    for field in ("data_seconds", "forward_seconds", "backward_seconds", "optimizer_seconds", "render_seconds"):
        sft[field] = _stats([s[field] for s in steps])
    transfers = {}
    for field in ("image_transfer_seconds", "input_hash_seconds", "preprocess_tokenize_other_transfer_seconds", "prepared_hash_seconds"):
        transfers[field] = _stats([s["input_profile"][field] for s in steps if field in s.get("input_profile", {})])
    quality = {**log["profile_config"], "sampler_gpu_event_instrumentation": bool(profile.get("sampler_gpu_stages"))}
    return {"mode": log["profile_config"]["mode"], "quality": quality,
        "scope": "PERFORMANCE ONLY; fresh Rust steps+fresh camera+actual policy actions+real SFT, nonexpert scripted targets",
        "warmup_train_decisions_excluded": warmup_decisions,
        "measured_train_decisions": len(selected), "measured_sft_updates": len(steps),
        "whole_instrumented_program_s": log["total_seconds"], "initial_setup_s": log["startup_seconds"],
        "reset_replay_validation_s": sum(e["reset_replay_seconds"] for e in log["episodes"]),
        "production_core_s": core, "amortized_core_s_per_decision": core/len(selected),
        "core_definition": "sum(nonoverlapping train decision total) + sum(complete optimizer batch total); excludes initial setup, final replay proofs, eval and progress JSON I/O",
        "physics_step_s": _stats([t["physics_seconds"] for t in selected]),
        "actual_policy_sampling_s": _stats(sampling), "sft_batch_s": _stats([s["step_seconds"] for s in steps]),
        "sft_components_inclusive_s": sft, "actual_sft_transfer_preprocess_components_s": transfers,
        "native_step_components_s": {name:_stats(values) for name,values in native_parts.items()},
        "sampler_gpu_events": {name:{**_stats(values), "total_gpu_s_per_measured_decision": sum(values)/len(selected)}
                               for name,values in gpu.items()},
        "gpu_event_scope": "MPS same-stream events, no per-denoise host synchronization; GPU component counts are not added to parent wall time",
        "eval_separate": [{"decisions": len(e["transitions"]),
            "physics_s": sum(t["physics_seconds"] for t in e["transitions"]),
            "policy_decision_s": sum(t["policy_seconds"] for t in e["transitions"]),
            "fresh_observation_render_and_label_s": sum(o["render_seconds"]+o["mapping_label_seconds"] for o in e["observations"])}
            for e in log["episodes"] if e["split"] != "train"],
        "progress_json_io_s_inclusive": sum(e["wall_s"] for e in profile["events"] if e["stage"] == "progress_json_write"),
        "action_parity": profile.get("action_parity", []), "actual_input_preview": profile.get("actual_input_preview"),
        "native_identity": log.get("physics"), "initial_parameter_sha256": profile.get("initial_parameter_sha256", {}),
        "model_config": profile.get("model_config", {}), "performance_source_sha256": log.get("performance_source_sha256", {}),
        "renderer_inputs": profile.get("renderer_inputs", []), "initial_observations": profile.get("initial_observations", []),
        "same_seed_render_probes": profile.get("same_seed_render_probes", []),
        "import_and_cli_startup_s": profile.get("import_and_cli_startup_s"),
        "memory_max_mps_driver_bytes": max(m["mps_driver_allocated_bytes"] for m in profile["memory"]),
        "queues": profile["queues"], "parameters": log["parameters"],
        "learning_or_full_task_claim": False}


def compare(baselines, candidates):
    if not baselines or not candidates:
        raise ValueError("Measured baselines and candidates required")
    reference = baselines[0]["quality"].copy(); reference.pop("mode")
    for row in baselines+candidates:
        actual = row["quality"].copy(); actual.pop("mode")
        if actual != reference or row["parameters"] != baselines[0]["parameters"]:
            raise ValueError("Quality/batch/history/native/freeze policy changed; not a controlled comparison")
        if row["measured_train_decisions"] != baselines[0]["measured_train_decisions"]:
            raise ValueError("Mixed timing populations")
    fingerprints = [row.get("initial_parameter_sha256", {}) for row in baselines+candidates]
    if any(fingerprints):
        if not all(fingerprints) or any(value != fingerprints[0] for value in fingerprints):
            raise ValueError("Missing or mismatched nonempty initial parameter fingerprints")
        for field in ("model_config", "performance_source_sha256", "renderer_inputs"):
            if any(row.get(field) != baselines[0].get(field) for row in baselines+candidates):
                raise ValueError(f"Controlled comparison input differs: {field}")
    baseline_core = [r["amortized_core_s_per_decision"] for r in baselines]
    candidate_core = [r["amortized_core_s_per_decision"] for r in candidates]
    baseline_sample = [r["actual_policy_sampling_s"]["mean_s"] for r in baselines]
    candidate_sample = [r["actual_policy_sampling_s"]["mean_s"] for r in candidates]
    return {"baseline_runs": len(baselines), "candidate_runs": len(candidates),
            "nonempty_initial_parameter_fingerprints_matched": bool(all(fingerprints)),
            "rgb_and_policy_trajectories_bitwise_equal": "not claimed; quantify saved initial RGB and same-seed probes separately",
            "baseline_core_s_per_decision": baseline_core, "candidate_core_s_per_decision": candidate_core,
            "observed_mean_core_wall_reduction_fraction": 1-statistics.mean(candidate_core)/statistics.mean(baseline_core),
            "baseline_mean_sampler_s": statistics.mean(baseline_sample), "candidate_mean_sampler_s": statistics.mean(candidate_sample),
            "observed_mean_sampler_wall_reduction_fraction": 1-statistics.mean(candidate_sample)/statistics.mean(baseline_sample),
            "caveat": "Small nonrandomized sequential runs; dynamic native/contact and GPU variation remain. Exact paired-action probe establishes unchanged action math, not identical cross-run Metal pixels/trajectories. Do not attribute all whole-run variation to one removed pass."}
