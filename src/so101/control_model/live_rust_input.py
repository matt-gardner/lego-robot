"""Benchmark-only Rust state tape + on-demand RGB; never loads stored images.

This is SFT over a small, unqualified Rust open-loop replay, NOT online RL or
accepted demonstrations. MuJoCo supplies compilation/FK and visual labels only.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import time

import numpy as np
import torch

from so101.control_model.simulation_dataset import EntityTrajectoryDataset


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def map_rust_state(world, model, data, names):
    """Use explicit named free-joint addresses; verify arm and object FK parity."""
    import mujoco as mj

    mapping = world.mapping()
    if mapping["body_names"] != list(names):
        raise ValueError("Explicit Rust body-name mapping differs from visual model")
    if mapping["joint_names"] != [model.joint(i).name for i in range(6)]:
        raise ValueError("Explicit Rust joint-name mapping differs from visual model")
    if mapping["link_names"] != [model.body(i).name for i in model.jnt_bodyid[:6]]:
        raise ValueError("Explicit Rust link-name mapping differs from visual model")
    data.qpos[:6] = world.joints()
    poses = np.asarray(world.poses())
    if poses.shape != (len(names), 7) or len(set(names)) != len(names):
        raise ValueError("Rust object mapping differs from compiled scene")
    for name, frame, expected_offset in zip(names, poses, mapping["qpos_offsets"], strict=True):
        body = model.body(name).id
        joint = model.body_jntadr[body]
        if model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("Rust object mapping requires named free bodies")
        address = model.jnt_qposadr[joint]
        if address != expected_offset:
            raise ValueError("Rust free-joint qpos address differs from visual model")
        data.qpos[address:address + 7] = frame
    data.qvel[:] = 0  # FK only: never use this visual data to advance dynamics.
    mj.mj_forward(model, data)
    for name, frame in zip(names, poses, strict=True):
        body = model.body(name).id
        np.testing.assert_allclose(data.xpos[body], frame[:3], atol=1e-7, rtol=0)
        assert abs(np.dot(data.xquat[body], frame[3:])) > 1 - 1e-7
    for body, frame in zip(model.jnt_bodyid[:6], world.arm_poses(), strict=True):
        np.testing.assert_allclose(data.xpos[body], frame[:3], atol=1e-7, rtol=0)
        assert abs(np.dot(data.xquat[body], frame[3:])) > 1 - 1e-7
    return data.qpos.copy()


class LiveRustDataset(EntityTrajectoryDataset):
    """Reuse production history/action/label assembly; override image source entirely."""

    def __init__(self, rows, renderer, model, data, horizon, history_steps=4):
        if not rows or any("qpos" not in row or "state_id" not in row for row in rows):
            raise ValueError("Live input needs explicit Rust poses and state identities")
        self.rows = rows
        self.renderer, self.model, self.data = renderer, model, data
        self.horizon, self.history_steps, self.max_entities = horizon, history_steps, 4
        self.phase_prompts = False
        self.episodes = [(Path("LIVE_RUST_NO_FILES"), {"task": "grasp",
                          "initial_history_action": rows[0]["state"]}, rows)]
        self.samples = [(0, i) for i in range(len(rows))]
        self.state_mean = np.asarray([row["state"] for row in rows], dtype=np.float32).mean(0)
        self.action_mean = np.asarray([row["action"] for row in rows], dtype=np.float32).mean(0)
        self.state_std = np.maximum(np.asarray([row["state"] for row in rows], dtype=np.float32).std(0), 1)
        self.action_std = np.maximum(np.asarray([row["action"] for row in rows], dtype=np.float32).std(0), 1)
        self.render_records = []
        self.generation = 0
        self.request_count = 0
        self.batch_cache = None

    def begin_batch(self, reuse_history=False):
        # Bounded by this batch only. Never reuse prior-update renders.
        self.batch_cache = {} if reuse_history else None

    def read_bytes(self, source, relative):
        raise AssertionError("Stored image/file fallback forbidden in live Rust input")

    def _image(self, source, row):
        from so101.pathtrace_recordings import restore_pose

        self.request_count += 1
        key = (row["state_id"], row["index"],
               np.asarray(row["qpos"], dtype=np.float64).tobytes())
        if self.batch_cache is not None and key in self.batch_cache:
            image, record = self.batch_cache[key]
            self.render_records.append({**record, "request_id": self.request_count,
                "reused_in_batch": True, "mapping_seconds": 0.,
                "scene_render_readback_seconds": 0., "tensor_preprocess_seconds": 0.,
                "scene_update_seconds": 0., "pathtrace_seconds": 0., "readback_convert_seconds": 0.})
            return image
        started = time.perf_counter()
        restore_pose(self.model, self.data, row)
        mapped = time.perf_counter()
        # Seed is tied to the state, not generation, for matched baseline/live comparisons.
        pixels = self.renderer.render(self.data, row["index"])
        rendered = time.perf_counter()
        image = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float() / 255
        self.generation += 1
        self.render_records.append({
            "render_id": self.generation, "request_id": self.request_count,
            "reused_in_batch": False, "state_id": row["state_id"],
            "frame_index": row["index"], "physics_time_s": row["physics_time_s"],
            "qpos_sha256": hashlib.sha256(np.asarray(row["qpos"], dtype=np.float64).tobytes()).hexdigest(),
            "camera_sha256": hashlib.sha256(self.data.cam_xpos.tobytes() + self.data.cam_xmat.tobytes()).hexdigest(),
            "image_sha256": tensor_hash(image), "mapping_seconds": mapped - started,
            "scene_render_readback_seconds": rendered - mapped,
            "tensor_preprocess_seconds": time.perf_counter() - rendered,
            **getattr(self.renderer, "last_timings", {}),
        })
        if self.batch_cache is not None:
            if len(self.batch_cache) >= 2*self.history_steps:
                raise ValueError("Benchmark history cache is limited to one batch2")
            self.batch_cache[key] = (image, self.render_records[-1])
        return image


def verify_consumed_images(batch, records):
    """Verify every history slot against the actual freshly returned renderer tensor."""
    images = batch["images"]
    flattened = images.flatten(0, 1)
    if len(flattened) != len(records):
        raise AssertionError("Missing live-render provenance at training input boundary")
    hashes = [tensor_hash(image) for image in flattened]
    if hashes != [row["image_sha256"] for row in records]:
        raise AssertionError("Model input differs from rendered tensors; no substitution allowed")
    return hashes


def instrumented_renderer(model, profile):
    """Split scene/trace/readback with identical synchronization in every mode."""
    from so101.pathtrace_recordings import FrameRenderer

    class ProfiledRenderer(FrameRenderer):
        def _pixels(self, scene, frame):
            import drjit as dr
            mi = self.mi
            before = time.perf_counter()
            image = mi.render(scene, seed=self.profile["seed"] + frame,
                              spp=self.profile["samples"])
            dr.eval(image)
            dr.sync_thread()
            traced = time.perf_counter()
            bitmap = mi.Bitmap(image * self.profile["exposure_gain"]).convert(
                mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True)
            pixels = np.asarray(bitmap).copy()
            self.last_timings = {"pathtrace_seconds": traced-before,
                                 "readback_convert_seconds": time.perf_counter()-traced}
            return pixels

        def render(self, data, frame):
            started = time.perf_counter()
            pixels = super().render(data, frame)
            self.last_timings["scene_update_seconds"] = max(
                0., time.perf_counter()-started-sum(self.last_timings.values()))
            return pixels

    return ProfiledRenderer(model, profile, variant="metal_ad_rgb", reuse_meshes=True)


@contextmanager
def observe_entity_forward(model, boundary):
    """Observe the actual method production SFT calls (not Module.forward hooks)."""
    original = model.forward_entity

    def observed(*inputs):
        started = time.perf_counter()
        boundary["forward_image_sha256"] = [tensor_hash(image) for image in inputs[0]]
        boundary["forward_image_devices"] = [str(image.device) for image in inputs[0]]
        boundary["forward_boundary_hash_seconds"] = time.perf_counter()-started
        boundary["model_input_boundary"] = "policy.model.forward_entity"
        return original(*inputs)

    with patch.object(model, "forward_entity", observed):
        yield
