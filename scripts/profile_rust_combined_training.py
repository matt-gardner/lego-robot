"""Bounded end-to-end Rust04→fresh wrist Metal→actual SmolVLA actions→Rust+SFT.

PERFORMANCE ONLY on benchmark fixtures; no online-RL/task-learning assertion.
Always launch via sync_gpu_dashboard.py --local --launch-command prepared.json.
"""
from __future__ import annotations

import time as _entry_time
_PROCESS_ENTRY = _entry_time.perf_counter()

import argparse
from contextlib import contextmanager
import functools
import hashlib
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
import so101.train_entity_sim as supervised
import so101.control_model.modeling_entity_smolvla as entity_model
import so101.control_model.projection_probe as projection_probe
import so101.control_model.vision_batching as vision_batching


class Recorder:
    def __init__(self):
        self.start = time.perf_counter()
        self.import_and_cli_startup_s = self.start-_PROCESS_ENTRY
        self.events = []
        self.stack = []
        self.memory = []
        self.native_profiles = []
        self.sampler_gpu_stages = []
        self.action_parity = []
        self.actual_input_preview = None
        self.model_config = {}
        self.initial_parameter_sha256 = {}
        self.renderer_inputs = []
        self.render_calls = []
        self.initial_observations = []
        self.same_seed_render_probes = []
        self.projection_probe_calls = []
        self.projection_source_observations = []
        self.projection_layer_mapping = []
        self.projection_replay_measurements = []
        self.vision_batch_calls = []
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
            if sync and torch.backends.mps.is_available():
                with self.stage("synchronization_before_"+name): torch.mps.synchronize()
            with self.stage(name):
                result = function(*args, **kwargs)
                if sync and torch.backends.mps.is_available():
                    with self.stage("synchronization_after_"+name): torch.mps.synchronize()
                return result
        return measured

    def snapshot(self):
        return {"clock": "serial perf_counter wall; nested stage durations are inclusive, DO NOT sum parents+children",
                "queues": {"worker_queue_seconds": 0., "ipc_seconds": 0., "scope": "serial baseline; no queue/worker/IPC exists"},
                "events": self.events, "memory": self.memory, "native_profiles": self.native_profiles,
                "sampler_gpu_stages": self.sampler_gpu_stages, "action_parity": self.action_parity,
                "actual_input_preview": self.actual_input_preview,
                "model_config": self.model_config, "initial_parameter_sha256": self.initial_parameter_sha256,
                "renderer_inputs": self.renderer_inputs, "render_calls": self.render_calls,
                "initial_observations": self.initial_observations, "same_seed_render_probes": self.same_seed_render_probes,
                "projection_probe_calls": self.projection_probe_calls,
                "projection_source_observations": self.projection_source_observations,
                "projection_layer_mapping": self.projection_layer_mapping,
                "projection_replay_measurements": self.projection_replay_measurements,
                "vision_batch_calls": self.vision_batch_calls,
                "elapsed_s": time.perf_counter()-self.start, "import_and_cli_startup_s": self.import_and_cli_startup_s,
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
    if args.mode == "batched-vision" and not args.vision_parity_probes:
        raise ValueError("Batched vision requires initial and mixed actual-history action parity probes")
    recorder = Recorder()
    source_hashes = {str(Path(module.__file__).resolve()): hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                     for module in (trainer, online, live, evaluation, recordings, entity_model, projection_probe, vision_batching)}
    source_hashes[str(Path(__file__).resolve())] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    original_sync = torch.mps.synchronize
    original_loader = supervised.SmolVLAPolicy.from_pretrained
    original_attach = supervised.attach_entity_modules
    def attach_modules(policy, config):
        with recorder.stage("entity_module_attach_startup"):
            result = original_attach(policy, config)
        for name, parameter in (("action_out_proj", policy.model.action_out_proj.weight),
                                ("history_motion_proj", policy.model.history_motion_proj[0].weight),
                                ("entity_numeric_proj", policy.model.entity_numeric_proj[0].weight)):
            recorder.initial_parameter_sha256[name] = live.tensor_hash(parameter.detach().float())
            recorder.model_config.setdefault("initial_parameter_dtypes", {})[name] = str(parameter.dtype)
        recorder.model_config["entity_model_class"] = type(policy.model).__name__
        if args.reference_initial_run is not None:
            reference = json.loads(args.reference_initial_run.read_text())
            previous = reference["combined_profile"]
            if reference["status"] != "completed" or not previous.get("initial_parameter_sha256"):
                raise RuntimeError("Reference run lacks completed nonempty initial parameter evidence")
            if previous["initial_parameter_sha256"] != recorder.initial_parameter_sha256 or previous["model_config"] != recorder.model_config:
                raise RuntimeError("Initial model parameters/config differ from the controlled reference run")
            if reference["performance_source_sha256"] != source_hashes:
                raise RuntimeError("Profiler/training source changed during the controlled comparison")
        return result
    def load_policy(*values, **kwargs):
        with recorder.stage("pretrained_policy_load_startup"):
            policy = original_loader(*values, **kwargs)
        recorder.model_config.update({key: getattr(policy.config, key) for key in ("num_steps", "chunk_size", "max_action_dim", "max_state_dim", "use_cache")})
        policy.to = recorder.wrap("model_parameter_device_transfer_startup", policy.to, sync=True)
        expert = policy.model.vlm_with_expert.lm_expert
        expert.float = recorder.wrap("expert_dtype_cast_startup", expert.float, sync=True)
        return policy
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
        # These fields describe the actual fixed FrameRenderer film, not a quality change.
        values[1].update(width=320, height=240)
        with recorder.stage("metal_renderer_startup"):
            renderer = original_renderer(*values, **kwargs)
        fields = ("geom_type", "geom_group", "geom_size", "geom_pos", "geom_quat", "geom_rgba",
                  "geom_matid", "mat_rgba", "mesh_vert", "mesh_normal", "mesh_face", "cam_fovy", "cam_pos", "cam_quat")
        recorder.renderer_inputs.append({"effective_profile": dict(renderer.profile),
            "variant": renderer.variant, "static_array_sha256": {name: hashlib.sha256(getattr(renderer.model, name).tobytes()).hexdigest() for name in fields}})
        original_render = renderer.render
        def render(data, frame):
            with recorder.stage("actual_metal_scene_trace_readback"):
                pixels = original_render(data, frame)
            recorder.render_calls.append({"decision": recorder.decision, "frame_index": frame,
                "effective_seed": renderer.profile["seed"]+frame, "samples": renderer.profile["samples"],
                "qpos_sha256": hashlib.sha256(data.qpos.tobytes()).hexdigest(),
                "camera_sha256": hashlib.sha256(data.cam_xpos.tobytes()+data.cam_xmat.tobytes()).hexdigest(),
                "rgb_u8_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()})
            return pixels
        renderer.render = render
        return renderer

    original_observe = trainer.RustOnlineLoop.observe
    def observe(loop):
        with recorder.stage("fresh_observation_total"):
            row = original_observe(loop)
        if row["index"] == 0:
            import cv2
            first = loop.pixels
            name = f"initial_observation_{len(recorder.initial_observations)}.png"
            if not cv2.imwrite(str(args.output/name), first[:, :, ::-1]):
                raise RuntimeError("Could not preserve actual initial RGB")
            image_hash = hashlib.sha256(first.tobytes()).hexdigest()
            assert image_hash == row["image_u8_sha256"]
            recorder.initial_observations.append({"file": name, "rgb_u8_sha256": image_hash,
                "state_id": row["state_id"], "camera_sha256": row["camera_sha256"],
                "qpos_sha256": hashlib.sha256(np.asarray(row["qpos"], dtype=np.float64).tobytes()).hexdigest(),
                "seed": loop.renderer.profile["seed"], "samples": 64})
            if args.render_repeat_probe:
                with recorder.stage("same_pose_same_seed_render_validation_probe"):
                    repeat = loop.renderer.render(loop.sim.data, row["index"])
                delta = first.astype(np.float64)-repeat.astype(np.float64)
                recorder.same_seed_render_probes.append({"state_id": row["state_id"], "seed": loop.renderer.profile["seed"],
                    "first_rgb_u8_sha256": image_hash, "repeat_rgb_u8_sha256": hashlib.sha256(repeat.tobytes()).hexdigest(),
                    "changed_channel_values": int(np.count_nonzero(delta)), "max_abs_u8": float(np.abs(delta).max()),
                    "mse_u8": float(np.mean(delta**2)), "normalized_mse": float(np.mean((delta/255)**2)),
                    "scope": "startup same-pose same-seed diagnostic only; repeated render NOT substituted into policy input"})
                assert hashlib.sha256(loop.pixels.tobytes()).hexdigest() == image_hash
        return row

    original_decision = trainer.policy_decision
    def decision(controller, loop):
        recorder.decision += 1
        if len(recorder.initial_parameter_sha256) != 3:
            raise RuntimeError("Profiling did not capture nonempty initial parameter fingerprints before policy use")
        model = controller.policy.model
        original_sample = model.sample_actions_entity
        spans = []
        projection_work = {}
        use_batched_vision = False
        original_prefix = model._prefix_with_entities
        def selected_prefix(*values, **kwargs):
            if not use_batched_vision:
                return original_prefix(*values, **kwargs)
            statistics = {}
            result = vision_batching.batched_history_prefix(original_prefix, model.vlm_with_expert,
                *values, statistics=statistics, **kwargs)
            recorder.vision_batch_calls.append({"decision": recorder.decision, **statistics})
            return result
        def control_sample(*values, **kwargs):
            nonlocal use_batched_vision
            if args.vision_parity_probes:
                if recorder.decision in (1, 4):
                    kwargs = dict(kwargs)
                    if kwargs.get("noise") is None:
                        state = values[4]
                        kwargs["noise"] = model.sample_noise((state.shape[0], model.config.chunk_size,
                                                              model.config.max_action_dim), state.device)
                    use_batched_vision = False
                    reference = original_sample(*values, **kwargs, return_tracking=False)
                    use_batched_vision = True
                    candidate = original_sample(*values, **kwargs, return_tracking=False)
                    torch.mps.synchronize()
                    try:
                        torch.testing.assert_close(reference[0], candidate[0], rtol=0, atol=0)
                    except AssertionError:
                        difference = (reference[0]-candidate[0]).abs()
                        original_json(args.output/"vision_parity_failure.json", {"decision": recorder.decision,
                            "candidate_rejected": True, "criterion": "bitexact actions, no tolerance relaxation",
                            "max_absolute_action_difference": float(difference.max()),
                            "different_action_elements": int((reference[0] != candidate[0]).sum()),
                            "reference_action_sha256": live.tensor_hash(reference[0]),
                            "candidate_action_sha256": live.tensor_hash(candidate[0]),
                            "noise_sha256": live.tensor_hash(kwargs["noise"]),
                            "actual_prepared_image_sha256": [live.tensor_hash(image) for image in values[0]],
                            "initial_parameter_sha256": recorder.initial_parameter_sha256,
                            "scope": "Same actual input/order/masks/model/weights/noise; no optimized acting before both gates pass"})
                        raise
                    recorder.action_parity.append({"decision": recorder.decision, "kind": "same-call history vision batching",
                        "exact_actual_mps_actions_equal": True, "mixed_history": recorder.decision == 4,
                        "actions_sha256": live.tensor_hash(candidate[0]), "noise_sha256": live.tensor_hash(kwargs["noise"]),
                        "denoising_steps_unchanged": model.config.num_steps,
                        "scope": "actual initial/mixed history, same input/order/masks/weights/noise; no cross-call features"})
                    use_batched_vision = args.mode == "batched-vision" and recorder.decision >= 5
                    return candidate if use_batched_vision else reference
                use_batched_vision = args.mode == "batched-vision" and recorder.decision >= 5
                return original_sample(*values, **kwargs, return_tracking=False)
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
            if args.projection_detail and recorder.decision == 2:
                vm = model.vlm_with_expert
                layers = vm.get_model_layers([vm.get_vlm_model().text_model, vm.lm_expert])[1]
                selected = {}
                for index, layer in enumerate(layers):
                    if layer is None or "cross" not in vm.attention_mode or (vm.self_attn_every_n_layers > 0 and index % vm.self_attn_every_n_layers == 0):
                        continue
                    selected[index] = layer
                    expert_index = next(i for i, expert in enumerate(vm.lm_expert.layers) if expert is layer)
                    recorder.projection_layer_mapping.append({"vlm_layer_index": index, "expert_layer_index": expert_index})
                    for operation in ("k_proj", "v_proj"):
                        linear = getattr(layer.self_attn, operation)
                        original_linear = linear.forward
                        def projection(values, _original=original_linear, _index=index, _operation=operation, _linear=linear):
                            recorder.projection_probe_calls.append({"decision": recorder.decision, "layer": _index,
                                "operation": _operation, "input_shape": list(values.shape), "weight_shape": list(_linear.weight.shape),
                                "dtype": str(values.dtype), "grad_enabled": torch.is_grad_enabled(),
                                "parameter_requires_grad_unchanged": _linear.weight.requires_grad})
                            result = _original(values)
                            key = (_index, _operation)
                            entry = projection_work.setdefault(key, {"function": _original,
                                "first_input": values, "first_output": result, "calls": 0})
                            entry.update(last_input=values, last_output=result, calls=entry["calls"]+1)
                            return result
                        # Small per-linear MPS event pairs can have invalid/equal timestamps;
                        # keep exact counts and use a coarse replay group, never invent zeros.
                        stack.enter_context(patch.object(linear, "forward", projection))
                original_cross = vm.forward_cross_attn_layer
                sources = {}
                def cross(*values, **kwargs):
                    index = values[2]; cache = kwargs.get("past_key_values")
                    if index in selected and cache is not None:
                        key, value = cache.layers[index].keys, cache.layers[index].values
                        first = sources.setdefault(index, (cache, key, value))
                        recorder.projection_source_observations.append({"decision": recorder.decision, "layer": index,
                            "same_cache_object": cache is first[0], "same_key_tensor_object": key is first[1],
                            "same_value_tensor_object": value is first[2], "key_shape": list(key.shape), "value_shape": list(value.shape),
                            "scope": "private prefix tensor identity within sampling call; no cross-call cache"})
                    return original_cross(*values, **kwargs)
                stack.enter_context(patch.object(vm, "forward_cross_attn_layer", cross))
            prefix_callable = gpu_timed(lambda values, kwargs: "batched_history_vision_prefix_embedding" if use_batched_vision else "vision_language_entity_prefix_embedding", selected_prefix) if args.sampler_detail else selected_prefix
            stack.enter_context(patch.object(model, "_prefix_with_entities", prefix_callable))
            if args.sampler_detail:
                stack.enter_context(patch.object(model.vlm_with_expert, "forward", gpu_timed(transformer_stage, model.vlm_with_expert.forward)))
                stack.enter_context(patch.object(model, "_tracking_predictions", gpu_timed("tracking_prediction_head", model._tracking_predictions)))
            stack.enter_context(patch.object(model, "sample_actions_entity",
                                recorder.wrap("actual_policy_action_sampling", control_sample, sync=True)))
            with recorder.stage("policy_decision_total"):
                result = original_decision(controller, loop)
        if projection_work:
            original_json(args.output/"projection_probe_partial.json", {"mapping": recorder.projection_layer_mapping,
                "calls": recorder.projection_probe_calls, "sources": recorder.projection_source_observations,
                "scope": "Counts/invariants preserved independently of optional GPU timer success"})
            with recorder.stage("actual_prefix_projection_group_replay_diagnostic"):
                measured = projection_probe.measure_projection_replay(projection_work,
                    denoising_steps=model.config.num_steps)
            recorder.projection_replay_measurements.append({"decision": recorder.decision, **measured})
            original_json(args.output/"projection_probe.json", {"mapping": recorder.projection_layer_mapping,
                "calls": recorder.projection_probe_calls, "sources": recorder.projection_source_observations,
                "measurement": measured})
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
            value["performance_source_sha256"] = source_hashes
            value["kind"] = "combined-rust-camera-policy-performance"
            value["performance_scope"] = "Actual per-decision Rust steps, fresh wrist RGB, actual policy sampling and real SFT updates; nonexpert scripted targets, NOT online RL or task learning"
            value["profile_config"] = {"mode": args.mode, "quality": "64spp320x240wrist", "batch": 2,
                                       "history": 4, "serial": True, "native_version": legophys.__version__}
        with recorder.stage("progress_json_write"):
            return original_json(path, value)

    with patch.object(torch.mps, "synchronize", recorder.wrap("mps_completion_wait", original_sync)), \
         patch.object(supervised.SmolVLAPolicy, "from_pretrained", staticmethod(load_policy)), \
         patch.object(trainer, "attach_entity_modules", attach_modules), \
         patch.object(trainer.RustOnlineLoop, "__init__", init), \
         patch.object(trainer, "instrumented_renderer", make_renderer), \
         patch.object(trainer, "policy_decision", decision), \
         patch.object(trainer, "atomic_json", write_json), \
         patch.object(trainer, "verify_consumed_images", verify_batch), \
         patch.object(online, "map_rust_state", recorder.wrap("rust_state_named_visual_fk_mapping", online.map_rust_state)), \
         patch.object(recordings, "restore_pose", recorder.wrap("history_pose_fk_restore", recordings.restore_pose)), \
         patch.object(trainer.RustOnlineLoop, "observe", observe), \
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
    offset = recorder.import_and_cli_startup_s
    original_json(args.output/"combined_host_trace.json", {"scope": "Host wall intervals only; GPU-stream durations and native counter deltas are separate, not invented contiguous kernels",
        "traceEvents": [{"name": "process_imports_and_cli", "ph": "X", "pid": 1, "tid": 1, "ts": 0., "dur": offset*1e6}] +
            [{"name": event["stage"], "ph": "X", "pid": 1, "tid": 1,
              "ts": (event["start_s"]+offset)*1e6, "dur": event["wall_s"]*1e6,
              "args": {"decision": event["decision"], "parent": event["parent"]}} for event in recorder.events]})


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
    parser.add_argument("--mode", choices=["baseline", "actions-only", "batched-vision"], default="baseline")
    parser.add_argument("--vision-parity-probes", action="store_true", help="Require bitexact actor actions at initial1 and mixed-history4; batching acting only begins5")
    parser.add_argument("--sampler-detail", action="store_true")
    parser.add_argument("--render-repeat-probe", action="store_true")
    parser.add_argument("--projection-detail", action="store_true", help="GPU/count prefix projections only at warmup decision2; no model optimization")
    parser.add_argument("--reference-initial-run", type=Path)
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
