"""Production wrist RGB/SFT adapter for numerically qualified limited-hold tapes.

No local dynamics, native snapshot reinterpretation or task-learning assertion.
Physical outcomes belong to recorded source episodes, not the policy being fit.
"""
from __future__ import annotations

import hashlib

import mujoco as mj
import numpy as np
import torch

from so101.control_model.live_rust_input import LiveRustDataset
from so101.rust_state_dataset import canonical
from so101.rust_wrist_bridge import (qpos_from_state, wrist_camera, verify_wrist_camera,
                                    camera_point_from_calibration)
from so101.robot_sim import BeamSimulation


def activate_gl(renderer):
    """Authoritative repo context ownership: make current AND rebind offscreen FBO."""
    if renderer._gl_context is None or renderer._mjr_context is None:
        raise ValueError("Live MuJoCo GL context required for segmentation preflight")
    renderer._gl_context.make_current()
    mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, renderer._mjr_context)


def close_gl_phase(sim):
    """State-only SFT phase barrier, NOT a claim of GL/Metal interoperation."""
    def forbidden(*args, **kwargs):
        raise RuntimeError("GL label phase is closed before Metal; interleaved GL/Metal not validated")
    sim._segmentation_image = forbidden
    sim.renderer.render = forbidden
    sim._gl_label_phase_closed = True


def segmentation_count(model, data, target, renderer):
    activate_gl(renderer)
    renderer.update_scene(data, camera="wrist_cam")
    renderer.enable_segmentation_rendering()
    try:
        pixels = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    ids = np.flatnonzero(model.geom_bodyid == model.body(target).id)
    return int((np.isin(pixels[..., 0], ids) & (pixels[..., 1] == mj.mjtObj.mjOBJ_GEOM)).sum())


def prepare_episode(corpus, episode_id):
    """Live GL segmentation/FK labels from exact derived visual model, no RGB files."""
    physical = corpus.physical
    original = physical._positive(episode_id)
    entry = corpus.episodes[episode_id]
    model, old_model = entry["model"], entry["original_model"]
    model.vis.quality.offsamples = old_model.vis.quality.offsamples = 0
    target = original["task"]["target_body_name"]
    names = original["mapping"]["body_names"]
    sim = BeamSimulation(model=model, object_names=tuple(names), distractor_names=())
    sim.active_target, sim.command_entities, sim.hide_unseen_centers = target, [(target, "object")], True
    source = physical.rows[episode_id]
    old_data = mj.MjData(old_model)
    old_renderer = mj.Renderer(old_model, height=240, width=320)
    records, checks = [], []
    try:
        for index in range(len(source)+1):
            terminal = index == len(source)
            row = source[-1] if terminal else source[index]
            state = row["post"] if terminal else row["pre"]
            derived = entry["labels"][-1]["post"] if terminal else entry["labels"][index]["pre"]
            qpos = qpos_from_state(state, original["mapping"], model.nq)
            sim.data.qpos[:] = qpos; sim.data.qvel[:] = 0
            mj.mj_forward(model, sim.data)
            camera = wrist_camera(model, sim.data)
            verify_wrist_camera(derived["camera"], camera)
            activate_gl(sim.renderer)
            labels = sim._recording_command_labels()
            if labels["command_visibility"][0] > .5:
                np.testing.assert_allclose(labels["command_boxes"][0][:2], derived["center_uv_normalized"], atol=2e-6, rtol=0)
                np.testing.assert_allclose(labels["command_depth_m"][0], derived["depth_m"], atol=1e-8, rtol=0)
                xyz = camera_point_from_calibration(labels["command_boxes"][0][:2], labels["command_depth_m"][0], camera)
                np.testing.assert_allclose(xyz, derived["target_camera_xyz_m"], atol=2e-7, rtol=0)
            records.append({"index": index, "qpos": qpos.tolist(), "physics_time_s": state["time_s"],
                "state_id": hashlib.sha256(canonical(state).encode()).hexdigest(),
                "state": sim.encode(np.asarray(state["joint_positions_rad"])).tolist(),
                "action": sim.encode(np.asarray(row["action"]["joint_targets_rad"])).tolist(),
                "phase": row["phase"], "camera": camera, **labels})
            if index == 74:
                # GL/Metal context ownership: finish all segmentation before Metal init.
                activate_gl(sim.renderer)
                sim._hold_sensor_mask = sim.target_mask(target).copy()
                sim._hold_sensor_mask_state_id = records[-1]["state_id"]
            if index in (0, 30, 55, 75, 95, len(source)):
                old_data.qpos[:] = qpos; mj.mj_forward(old_model, old_data)
                before = segmentation_count(old_model, old_data, target, old_renderer)
                activate_gl(sim.renderer)
                after = int(sim.target_mask(target).sum())
                if before != 0:
                    raise AssertionError("Expected original group3 target to be hidden; source contract changed")
                checks.append({"index": index, "phase": row["phase"],
                               "original_target_pixels": before, "derived_target_pixels": after})
        if not any(row["derived_target_pixels"] > 0 for row in checks):
            raise AssertionError("Derived target has no measured wrist segmentation pixels")
    finally:
        old_renderer.close()
    label_hashes = {r["state_id"]: hashlib.sha256(canonical({k:v for k,v in r.items()
        if k.startswith("command_") or k in ("qpos", "camera", "state_id")}).encode()).hexdigest() for r in records}
    return sim, records, {"episode_id": episode_id, "pose_keyed_label_sha256": label_hashes, "segmentation_pixel_checks": checks,
        "visible_pre_observations": sum(r["command_visibility"][0] > .5 for r in records[:-1]),
        "pre_observations": len(source), "projection_and_camera_roundtrip_passed": True,
        "sensor_check_mask_sha256": hashlib.sha256(sim._hold_sensor_mask.tobytes()).hexdigest(),
        "sensor_check_mask_state_id": sim._hold_sensor_mask_state_id,
        "target_representation": "exact verified64cell solid appearance; NOT original CAD",
        "dynamics": "recorded source0.3; no native reset or local stepping during SFT"}


def training_normalization(rows):
    """Fit once on TRAIN actual valid transitions only; never held-out states/actions."""
    result = {}
    for key in ("state", "action"):
        values = np.asarray([row[key] for row in rows[:-1]], dtype=np.float32)
        result[key+"_mean"] = values.mean(0).tolist()
        result[key+"_std"] = np.maximum(values.std(0), 1).tolist()
    return result


class WristHoldDataset(LiveRustDataset):
    def __init__(self, rows, renderer, model, data, horizon, normalization):
        super().__init__(rows, renderer, model, data, horizon)
        self.valid_transitions = len(rows)-1
        self.samples = [(0, i) for i in range(self.valid_transitions)]
        for key in ("state_mean", "state_std", "action_mean", "action_std"):
            value = np.asarray(normalization[key], dtype=np.float32)
            if value.shape != (6,) or not np.isfinite(value).all() or (key.endswith("std") and (value <= 0).any()):
                raise ValueError("Invalid fixed TRAIN normalization")
            setattr(self, key, value)

    def __getitem__(self, index):
        result = super().__getitem__(index)
        # Terminal post-state provides valid next-frame labels but is NOT a command target.
        result["action_is_pad"] |= torch.arange(self.horizon)+index >= self.valid_transitions
        # Production base dataset assumes FOV61; replace with actual declared calibration,
        # even though this revision happens to have61. Do not retain a hidden assumption.
        position = torch.zeros_like(result["entity_camera_position"])
        for entity in range(self.max_entities):
            if result["entity_depth_valid"][entity] > .5:
                xyz = camera_point_from_calibration(result["entity_box"][entity, :2].numpy(),
                    float(result["entity_depth_m"][entity]), self.rows[index]["camera"])
                position[entity] = torch.from_numpy(xyz.astype(np.float32))
        result["entity_camera_position"] = position
        return result
