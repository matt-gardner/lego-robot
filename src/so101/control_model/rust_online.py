"""Rust-only closed-loop plumbing; benchmark fixtures do not qualify task learning.

MuJoCo is a read-only FK/visual-label adapter here. Contact grading uses cold
Rust queries at returned poses, never MuJoCo contacts or cached solver peaks.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path
import time

import numpy as np
import torch

from so101.control_model.live_rust_input import LiveRustDataset, map_rust_state


def runtime_identity():
    import legophys._native as native
    return {"package_version": importlib.metadata.version("legophys"),
            "native_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()}


def restore_same_build(snapshot, identity):
    """Never interpret foreign-version/platform snapshots as equivalent episodes."""
    if runtime_identity() != identity:
        raise ValueError("Snapshot requires the exact recorded legophys version/native build")
    from legophys import World
    return World.restore(snapshot)


class RetainedLiftGrade:
    """Evaluation parity with entity evaluator's 5cm/1s/bilateral/no-wrong lift rule.

    This is NOT canonical corpus admission: cold Rust overlap contacts replace
    MuJoCo contacts. It does not certify force closure, solver convergence or a
    supported free-space hold. At least one real second must be observed.
    """
    def __init__(self, names, initial_poses, target, fps, body_ids):
        if target not in names or fps <= 0 or int(fps) != fps:
            raise ValueError("Named target and integer observation fps required")
        self.names, self.target, self.fps = list(names), target, int(fps)
        self.body_ids = list(body_ids)
        if len(set(body_ids)) != len(names) or len(body_ids) != len(names) or 0 in body_ids:
            raise ValueError("Explicit unique native dynamic-body mapping required")
        self.initial_z = np.asarray(initial_poses)[:, 2].copy()
        self.retained = 0
        self.wrong_object = False
        self.success = False

    def update(self, poses, current_arm_contacts):
        lifts = np.asarray(poses)[:, 2] - self.initial_z
        # Native tuple=(link_id, object_id, signed_gap_m), fixed/moving jaws=4/5.
        contacts = {body: set() for body in self.body_ids}
        for link, body, gap in current_arm_contacts:
            if gap < 0 and link in (4, 5) and body in contacts:
                contacts[body].add(link)
        held = [i for i, lift in enumerate(lifts) if lift >= .05 and contacts[self.body_ids[i]] == {4, 5}]
        target_id = self.names.index(self.target)
        self.wrong_object |= any(i != target_id for i in held)
        self.retained = self.retained + 1 if target_id in held else 0
        self.success |= self.retained >= self.fps and not self.wrong_object
        return {"success": bool(self.success and not self.wrong_object),
                "wrong_object": bool(self.wrong_object), "retained_observations": self.retained,
                "required_observations": self.fps, "target_lift_m": float(lifts[target_id]),
                "contact_semantics": "cold Rust overlap at post-correction returned pose"}


class RustOnlineLoop:
    """Own world progression and expose only visual/state reads to EntityPolicy."""
    def __init__(self, world, sim, names, renderer, ticks, target, fps):
        if not isinstance(ticks, int) or ticks <= 0 or abs(ticks * world.dt - 1/fps) > 1e-10:
            raise ValueError("Action ticks must match observation fps exactly")
        self.world, self.sim, self.names, self.renderer = world, sim, list(names), renderer
        self.ticks, self.target, self.fps = ticks, target, fps
        self.identity = runtime_identity()
        self.initial_snapshot = world.save()
        self.snapshot_sha256 = hashlib.sha256(self.initial_snapshot).hexdigest()
        self.initial_poses = np.asarray(world.poses()).copy()
        self.grade = RetainedLiftGrade(names, self.initial_poses, target, fps, world.mapping()["body_ids"])
        self.observations, self.transitions = [], []
        self.pixels = None

    def __getattr__(self, name):
        # EntityPolicy needs visual labels/limits; never expose BeamSimulation.step.
        if name in ("step", "reset"):
            raise AttributeError(name)
        return getattr(self.sim, name)

    def state(self):
        return self.sim.encode(np.asarray(self.world.joints()))

    def image(self):
        if self.pixels is None:
            raise RuntimeError("Call observe before reading the visual observation")
        return self.pixels.copy()

    def observe_state(self):
        """CPU nonlearning reset/action parity only; never invent RGB or visual labels.

        Policy image access is deliberately invalidated. This is not a fallback
        for rendering failures and cannot supply a visual training observation.
        """
        started = time.perf_counter()
        qpos = map_rust_state(self.world, self.sim.model, self.sim.data, self.names)
        self.sim.data.time = self.world.time
        self.pixels = None
        record = {"index": len(self.observations), "tick": self.world.tick,
                  "physics_time_s": self.world.time, "qpos": qpos.tolist(),
                  "state": self.state().tolist(),
                  "state_id": hashlib.sha256(qpos.tobytes()+str(self.world.tick).encode()).hexdigest(),
                  "observation_scope": "state-only CPU nonlearning check; no visual policy input",
                  "mapping_seconds": time.perf_counter()-started}
        self.observations.append(record)
        return record

    def observe(self):
        if self.renderer is None:
            raise RuntimeError("RGB observation requires an actual renderer; state-only checks must use observe_state explicitly")
        started = time.perf_counter()
        qpos = map_rust_state(self.world, self.sim.model, self.sim.data, self.names)
        self.sim.data.time = self.world.time
        labels = self.sim._recording_command_labels()
        mapped = time.perf_counter()
        self.pixels = self.renderer.render(self.sim.data, len(self.observations))
        record = {"index": len(self.observations), "tick": self.world.tick,
                  "physics_time_s": self.world.time, "qpos": qpos.tolist(),
                  "state": self.state().tolist(), **labels,
                  "state_id": hashlib.sha256(qpos.tobytes() + str(self.world.tick).encode()).hexdigest(),
                  "image_u8_sha256": hashlib.sha256(self.pixels.tobytes()).hexdigest(),
                  "camera_sha256": hashlib.sha256(self.sim.data.cam_xpos.tobytes()
                                                   + self.sim.data.cam_xmat.tobytes()).hexdigest(),
                  "mapping_label_seconds": mapped-started,
                  "render_seconds": time.perf_counter()-mapped,
                  **getattr(self.renderer, "last_timings", {})}
        self.observations.append(record)
        return record

    def advance(self, encoded_action):
        if not self.observations or self.observations[-1]["tick"] != self.world.tick:
            raise RuntimeError("Each action needs a fresh current Rust observation")
        # Production boundary handling, including refusal of gross arm violations.
        goal, correction = self.sim.bounded_policy_action(encoded_action)
        pre = self.observations[-1]
        started = time.perf_counter()
        self.world.control(goal.tolist())  # absolute position targets, radians
        self.world.step(self.ticks)
        physics_seconds = time.perf_counter()-started
        if self.world.tick != pre["tick"] + self.ticks:
            raise AssertionError("Rust did not advance exactly the requested action ticks")
        query_started = time.perf_counter()
        contacts = self.world.current_arm_contacts()
        grade = self.grade.update(self.world.poses(), contacts)
        row = {"pre_state_id": pre["state_id"], "pre_tick": pre["tick"],
               "post_tick": self.world.tick, "joint_targets_rad": goal.tolist(),
               "raw_policy_action_encoded": np.asarray(encoded_action).tolist(),
               "executed_action": self.sim.encode(goal).tolist(), "boundary_correction": correction,
               "per_joint_boundary_correction_encoded": (np.asarray(encoded_action)-self.sim.encode(goal)).tolist(),
               "measured_pre_state_encoded": pre.get("state"),
               "measured_post_joints_rad": self.world.joints(),
               "measured_post_state_encoded": self.state().tolist(),
               "physics_seconds": physics_seconds, "grade": grade,
               "cold_post_arm_contacts": contacts, "cached_preintegration_jaw_loads_n": self.world.jaw_loads(self.world.mapping()["body_ids"][self.names.index(self.target)]),
               "observer_seconds": time.perf_counter()-query_started}
        self.transitions.append(row)
        return row

    def verify_reset_replay(self):
        """Replay executed MODEL actions, not teacher actions; exact state and grade parity."""
        replay = restore_same_build(self.initial_snapshot, self.identity)
        grade = RetainedLiftGrade(self.names, self.initial_poses, self.target, self.fps, self.world.mapping()["body_ids"])
        for index, row in enumerate(self.transitions):
            replay.control(row["joint_targets_rad"])
            replay.step(self.ticks)
            if grade.update(replay.poses(), replay.current_arm_contacts()) != row["grade"]:
                raise AssertionError("Snapshot replay grading differs")
            if index + 1 < len(self.observations):
                expected = self.observations[index+1]
                actual = map_rust_state(replay, self.sim.model, self.sim.data, self.names)
                np.testing.assert_array_equal(actual, expected["qpos"])
                if replay.tick != expected["tick"]:
                    raise AssertionError("Snapshot replay observation clock differs")
        np.testing.assert_array_equal(replay.poses(), self.world.poses())
        np.testing.assert_array_equal(replay.joints(), self.world.joints())
        return {"snapshot_same_build": True, "exact_state_replay": True,
                "exact_grade_replay": True, "transitions": len(self.transitions)}


class OnlineTeacherDataset(LiveRustDataset):
    """Scripted target supervision at visited states; NOT expert labels or RL.

    History contains executed policy actions, never teacher targets. Only the
    present target is supervised; future actions/auxiliary dynamics labels are
    deliberately not optimized when the policy executed a different action.
    """
    def __init__(self, rows, renderer, model, data, horizon, normalization, initial_action):
        super().__init__(rows, renderer, model, data, horizon)
        for key in ("state_mean", "state_std", "action_mean", "action_std"):
            value = np.asarray(normalization[key], dtype=np.float32)
            if value.shape != (6,) or not np.isfinite(value).all() or (key.endswith("std") and (value <= 0).any()):
                raise ValueError("Invalid fixed training normalization")
            setattr(self, key, value)
        self.episodes[0][1]["initial_history_action"] = initial_action

    def __getitem__(self, index):
        result = super().__getitem__(index)
        history = np.arange(index-self.history_steps+1, index+1).clip(0)
        initial = self.episodes[0][1]["initial_history_action"]
        actions = np.asarray([initial if i == 0 else self.rows[i-1]["executed_action"]
                              for i in history], dtype=np.float32)
        result["history_action"] = torch.from_numpy((actions-self.action_mean)/self.action_std)
        result["action_is_pad"][1:] = True
        return result
