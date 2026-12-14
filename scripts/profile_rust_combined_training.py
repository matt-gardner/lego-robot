"""Bounded end-to-end Rust04→fresh wrist Metal→actual SmolVLA actions→Rust+SFT.

PERFORMANCE ONLY on benchmark fixtures; no online-RL/task-learning assertion.
Always launch via sync_gpu_dashboard.py --local --launch-command prepared.json.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import functools
import json
from pathlib import Path
import resource
import time
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch

import train_rust_online as trainer
import so101.control_model.rust_online as online
import so101.control_model.live_rust_input as live
import so101.evaluate_entity_sim as evaluation
import so101.pathtrace_recordings as recordings


class Recorder:
    def __init__(self):
        self.start = time.perf_counter()
        self.events = []
        self.stack = []
        self.memory = []
        self.native_profiles = []
        self.sampler_gpu_stages = []
        self.action_parity = []
        self.actual_input_preview = None
        self.decision = 0

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        parent = self.stack[-1] if self.stack else None
        self.stack.append(name)
        try:
            yield
        finally:
            self.stack.pop()
            self.events.append({"stage": name, "parent": parent, "decision": self.decision,
                                "start_s": start-self.start, "wall_s": time.perf_counter()-start})

    def wrap(self, name, function, sync=False):
        @functools.wraps(function)
        def measured(*args, **kwargs):
            if sync and torch.backends.mps.is_available(): torch.mps.synchronize()
            with self.stage(name):
                result = function(*args, **kwargs)
                if sync and torch.backends.mps.is_available(): torch.mps.synchronize()
                return result
        return measured

    def snapshot(self):
        return {"clock": "serial perf_counter wall; nested stage durations are inclusive, DO NOT sum parents+children",
                "queues": {"worker_queue_seconds": 0., "ipc_seconds": 0., "scope": "serial baseline; no queue/worker/IPC exists"},
                "events": self.events, "memory": self.memory, "native_profiles": self.native_profiles,
                "sampler_gpu_stages": self.sampler_gpu_stages, "action_parity": self.action_parity,
                "actual_input_preview": self.actual_input_preview,
                "elapsed_s": time.perf_counter()-self.start,
                "process_peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


class WorldProfile:
    def __init__(self, world, recorder):
        self._world, self.recorder = world, recorder

    def __getattr__(self, name):
        return getattr(self._world, name)

    def control(self, targets):
        with self.recorder.stage("rust_absolute_radian_control"):
            return self._world.control(targets)

    def step(self, ticks):
        before = self._world.profile()
        with self.recorder.stage("rust_step"):
            result = self._world.step(ticks)
        after = self._world.profile()
        names = ["broad_setup_nonpair_pile", "pile_narrow_rows", "arm_prepare", "solver",
                 "joint_projection", "arm_geometry_projection", "residual_integration_pile_projection"]
        self.recorder.native_profiles.append({"tick": self._world.tick, "ticks_requested": ticks,
            "raw_world_profile_cumulative_s": after,
            "native_stage_delta_s": dict(zip(names, (np.asarray(after)-before).tolist(), strict=True)) if before is not None else None,
            "solver_peak_depth_m": result,
            "scope": "native step-only cumulative wall counters differenced before/after; cold queries excluded; normal PyO3 methods hold GIL"})
        if not np.isfinite(self._world.poses()).all() or not np.isfinite(self._world.joints()).all():
            raise FloatingPointError("Nonfinite Rust returned state")
        return result

    def current_arm_contacts(self):
        with self.recorder.stage("rust_cold_post_arm_contact_query"):
            return self._world.current_arm_contacts()

    def jaw_loads(self, body):
        with self.recorder.stage("rust_cached_jaw_load_read"):
            return self._world.jaw_loads(body)


def run(args):
    import legophys
    if legophys.__version__ != "0.4.0":
        raise RuntimeError("Combined timing requires explicit isolated native04, no old snapshot migration")
    recorder = Recorder()
    original_init = trainer.RustOnlineLoop.__init__
    def init(loop, world, *values, **kwargs):
        with recorder.stage("loop_fresh_snapshot_setup"):
            original_init(loop, WorldProfile(world, recorder), *values, **kwargs)
        sim = loop.sim
        original_seg = sim._segmentation_image
        def correct_owned_segmentation():
            # The authoritative repository restore is make-current AND offscreen FBO rebind.
            with recorder.stage("gl_context_and_offscreen_fbo_restore"):
                sim.renderer._gl_context.make_current()
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, sim.renderer._mjr_context)
            with recorder.stage("gl_segmentation_render_readback"):
                return original_seg()  # Invalid segids raise; never clip or mask them.
        sim._segmentation_image = correct_owned_segmentation
        sim._recording_command_labels = recorder.wrap("visual_entity_label_assembly", sim._recording_command_labels)

    original_renderer = trainer.instrumented_renderer
    def make_renderer(*values, **kwargs):
        with recorder.stage("metal_renderer_startup"):
            renderer = original_renderer(*values, **kwargs)
        renderer.render = recorder.wrap("actual_metal_scene_trace_readback", renderer.render)
        return renderer

    original_decision = trainer.policy_decision
    def decision(controller, loop):
        recorder.decision += 1
        model = controller.policy.model
        original_sample = model.sample_actions_entity
        spans = []
        def control_sample(*values, **kwargs):
            if args.mode == "baseline":
                return original_sample(*values, **kwargs)
            if recorder.decision == 1:
                # Actual live inputs, same model, same fixed noise, unchanged flow steps.
                kwargs = dict(kwargs)
                if kwargs.get("noise") is None:
                    state = values[4]
                    kwargs["noise"] = model.sample_noise((state.shape[0], model.config.chunk_size,
                                                          model.config.max_action_dim), state.device)
                reference = original_sample(*values, **kwargs, return_tracking=True)
                candidate = original_sample(*values, **kwargs, return_tracking=False)
                torch.mps.synchronize()
                torch.testing.assert_close(reference[0], candidate[0], rtol=0, atol=0)
                recorder.action_parity.append({"decision": 1, "exact_actual_mps_actions_equal": True,
                    "actions_sha256": live.tensor_hash(candidate[0]), "noise_sha256": live.tensor_hash(kwargs["noise"]),
                    "denoising_steps_unchanged": model.config.num_steps,
                    "scope": "paired action-only/full outputs on identical actual live input+noise; startup only, excluded from steady timing"})
                return candidate
            return original_sample(*values, **kwargs, return_tracking=False)
        def gpu_timed(name, function):
            @functools.wraps(function)
            def measured(*values, **kwargs):
                stage = name(values, kwargs) if callable(name) else name
                first = torch.mps.Event(enable_timing=True); last = torch.mps.Event(enable_timing=True)
                first.record()
                result = function(*values, **kwargs)
                last.record()
                spans.append((stage, first, last))
                return result
            return measured
        def transformer_stage(values, kwargs):
            prefix, suffix = kwargs["inputs_embeds"]
            if prefix is not None and suffix is None: return "prefix_transformer_prefill"
            if prefix is None: return "denoise_suffix_transformer"
            return "unused_final_tracking_full_transformer"
        from contextlib import ExitStack
        with ExitStack() as stack:
            if args.sampler_detail:
                stack.enter_context(patch.object(model, "_prefix_with_entities", gpu_timed("vision_language_entity_prefix_embedding", model._prefix_with_entities)))
                stack.enter_context(patch.object(model.vlm_with_expert, "forward", gpu_timed(transformer_stage, model.vlm_with_expert.forward)))
                stack.enter_context(patch.object(model, "_tracking_predictions", gpu_timed("tracking_prediction_head", model._tracking_predictions)))
            stack.enter_context(patch.object(model, "sample_actions_entity",
                                recorder.wrap("actual_policy_action_sampling", control_sample, sync=True)))
            with recorder.stage("policy_decision_total"):
                result = original_decision(controller, loop)
        for stage, first, last in spans:
            recorder.sampler_gpu_stages.append({"decision": recorder.decision, "stage": stage,
                "gpu_elapsed_s": first.elapsed_time(last)/1000.,
                "scope": "MPS same-stream events, read only after sampler synchronization; no per-denoise host sync"})
        recorder.memory.append({"decision": recorder.decision,
            "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory()})
        return result

    original_verify = trainer.verify_consumed_images
    def verify_batch(value, records):
        hashes = original_verify(value, records)
        if recorder.actual_input_preview is None:
            from train_rust_hold_imitation import persist_batch_preview
            recorder.actual_input_preview = persist_batch_preview(value, records, args.output/"actual_combined_input.png")
        return hashes

    original_json = trainer.atomic_json
    def write_json(path, value):
        if Path(path).name == "live_input_training.json":
            value["combined_profile"] = recorder.snapshot()
            value["kind"] = "combined-rust-camera-policy-performance"
            value["performance_scope"] = "Actual per-decision Rust steps, fresh wrist RGB, actual policy sampling and real SFT updates; nonexpert scripted targets, NOT online RL or task learning"
            value["profile_config"] = {"mode": args.mode, "quality": "64spp320x240wrist", "batch": 2,
                                       "history": 4, "serial": True, "native_version": legophys.__version__}
        with recorder.stage("progress_json_write"):
            return original_json(path, value)

    with patch.object(trainer.RustOnlineLoop, "__init__", init), \
         patch.object(trainer, "instrumented_renderer", make_renderer), \
         patch.object(trainer, "policy_decision", decision), \
         patch.object(trainer, "atomic_json", write_json), \
         patch.object(trainer, "verify_consumed_images", verify_batch), \
         patch.object(online, "map_rust_state", recorder.wrap("rust_state_named_visual_fk_mapping", online.map_rust_state)), \
         patch.object(recordings, "restore_pose", recorder.wrap("history_pose_fk_restore", recordings.restore_pose)), \
         patch.object(trainer.RustOnlineLoop, "observe", recorder.wrap("fresh_observation_total", trainer.RustOnlineLoop.observe)), \
         patch.object(trainer.RustOnlineLoop, "advance", recorder.wrap("rust_action_and_post_grade_total", trainer.RustOnlineLoop.advance)), \
         patch.object(trainer.RustOnlineLoop, "verify_reset_replay", recorder.wrap("samebuild_reset_action_grade_replay", trainer.RustOnlineLoop.verify_reset_replay)), \
         patch.object(evaluation.EntityPolicy, "command_inputs", recorder.wrap("policy_input_assembly_total", evaluation.EntityPolicy.command_inputs)), \
         patch.object(evaluation.EntityPolicy, "_tokens", recorder.wrap("policy_tokenization_and_token_transfer", evaluation.EntityPolicy._tokens, sync=True)), \
         patch.object(evaluation, "prepare_history_images", recorder.wrap("policy_image_preprocessing", evaluation.prepare_history_images, sync=True)), \
         patch.object(trainer, "optimize", recorder.wrap("real_sft_batch_total", trainer.optimize)), \
         patch.object(live.LiveRustDataset, "__getitem__", recorder.wrap("history_data_assembly", live.LiveRustDataset.__getitem__)), \
         patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden in combined profiling")):
        with recorder.stage("whole_program"):
            trainer.run(args)
    original_json(args.output/"combined_profile.json", recorder.snapshot())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--eval-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=int, default=12)
    parser.add_argument("--eval-decisions", type=int, default=2)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=64000)
    parser.add_argument("--pretrained", default="lerobot/smolvla_base")
    parser.add_argument("--mode", choices=["baseline", "actions-only"], default="baseline")
    parser.add_argument("--sampler-detail", action="store_true")
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    args = parser.parse_args(); args.output_created_this_process = False
    try:
        run(args)
    except Exception as error:
        path = args.output/"live_input_training.json"
        if args.output_created_this_process and path.exists():
            value = json.loads(path.read_text()); value.update(status="error", error=f"{type(error).__name__}: {error}")
            from so101.cloud_checkpoint import atomic_json
            atomic_json(path, value)
        raise
