"""Headless, read-only saved-pile drift and throughput benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np


PROFILES = ("baseline", "elliptic", "noslip", "implicitfast", "sleep", "half-timestep",
            "geom-solref-2ms", "pyramidal", "no-noslip", "firm-contact")


def pose_drift(initial: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    translation = np.linalg.norm(current[:, :3] - initial[:, :3], axis=1)
    dots = np.abs(np.sum(current[:, 3:7] * initial[:, 3:7], axis=1))
    return translation, 2 * np.arccos(np.clip(dots, 0., 1.))


def benchmark(model_path: Path, state_path: Path, *, seconds: float = 10.,
              profile: str = "baseline", sample_seconds: float = .1,
              contact_bodies: tuple[str, ...] = ()) -> dict:
    if not math.isfinite(seconds) or seconds < 10:
        raise ValueError("Drift hold must last at least 10 simulated seconds")
    if not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError("Sample interval must be positive and finite")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    model = mujoco.MjModel.from_binary_path(str(model_path))
    state = json.loads(state_path.read_text())
    if state["physics_version"] != mujoco.__version__:
        raise ValueError("Saved state uses a different MuJoCo version")
    if profile == "elliptic":
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 10
    elif profile == "noslip":
        model.opt.noslip_iterations = 10
    elif profile == "implicitfast":
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    elif profile == "sleep":
        model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    elif profile == "half-timestep":
        model.opt.timestep /= 2
    elif profile == "geom-solref-2ms":
        model.geom_solref[:, :] = [.002, 1.]
    elif profile == "pyramidal":
        model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    elif profile == "no-noslip":
        model.opt.noslip_iterations = 0
    elif profile == "firm-contact":
        model.geom_solref[:] = [.002, 1.]
        model.geom_solimp[:] = [.99, .999, .00002, .5, 2.]
        model.pair_solref[:] = [.002, 1.]
        model.pair_solimp[:] = [.99, .999, .00002, .5, 2.]
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    data = mujoco.MjData(model)
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.asarray(state["integration_state"], dtype=float)
    if integration.shape != (mujoco.mj_stateSize(model, specification),):
        raise ValueError("Saved state does not fit binary model")
    mujoco.mj_setState(model, data, integration, specification)
    if not np.array_equal(data.qpos, state["qpos"]):
        raise ValueError("Integration state disagrees with saved qpos")
    mujoco.mj_forward(model, data)
    bodies = [b for b in range(1, model.nbody) if model.body_jntadr[b] >= 0
              and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    if not bodies:
        raise ValueError("Benchmark requires free pieces")
    addresses = [int(model.jnt_qposadr[model.body_jntadr[b]]) for b in bodies]
    poses = lambda: np.array([data.qpos[q:q + 7] for q in addresses])
    initial = poses()
    max_translation = np.zeros(len(bodies))
    max_rotation = np.zeros(len(bodies))
    tracked = {model.body(name).id for name in contact_bodies}
    contacts = {}
    trace = []
    start_time = float(data.time)
    next_sample = start_time
    started = time.perf_counter()
    steps = 0
    while True:
        if data.time >= next_sample or data.time - start_time >= seconds:
            mujoco.mj_forward(model, data)
            translation, rotation = pose_drift(initial, poses())
            max_translation = np.maximum(max_translation, translation)
            max_rotation = np.maximum(max_rotation, rotation)
            trace.append({
                "seconds": float(data.time - start_time), "kinetic_energy_j": float(data.energy[1]),
                "maximum_translation_m": float(max(translation)),
                "maximum_rotation_rad": float(max(rotation)), "contacts": int(data.ncon),
                "maximum_penetration_m": max((max(0., -float(c.dist)) for c in data.contact), default=0.),
            })
            # Compare matched geom pairs, not unrelated contacts elsewhere on a piece.
            sampled = {}
            for contact_index, contact in enumerate(data.contact):
                for focal, other, sign in ((contact.geom1, contact.geom2, 1.),
                                           (contact.geom2, contact.geom1, -1.)):
                    body = int(model.geom_bodyid[focal])
                    if body not in tracked:
                        continue
                    key = (int(focal), int(other))
                    normal = sign * contact.frame[:3]
                    local = data.xmat[body].reshape(3, 3).T @ normal
                    depth = max(0., -float(contact.dist))
                    if key not in sampled or depth > sampled[key][0]:
                        force = np.empty(6)
                        mujoco.mj_contactForce(model, data, contact_index, force)
                        sampled[key] = (depth, normal.copy(), local, float(force[0]))
            for (focal, other), (depth, normal, local, force) in sampled.items():
                key = f"{focal}:{other}"
                record = contacts.setdefault(key, {
                    "body": model.body(int(model.geom_bodyid[focal])).name,
                    "geom": model.geom(focal).name, "other_geom": model.geom(other).name,
                    "other_body": model.body(int(model.geom_bodyid[other])).name,
                    "samples": 0, "maximum_penetration_m": 0.,
                    "world_normal_flips": 0, "local_normal_flips": 0,
                    "minimum_successive_world_normal_dot": 1.,
                    "minimum_successive_local_normal_dot": 1.,
                    "first_world_normal": normal.tolist(),
                    "maximum_normal_force_n": 0.,
                    "maximum_normal_force_at_world_flip_n": 0.,
                    "maximum_normal_force_at_local_flip_n": 0.,
                    "world_flips_above_1mn": 0, "local_flips_above_1mn": 0,
                })
                if record["samples"] and data.time - record["last_time"] <= sample_seconds * 2.1:
                    for frame, value in (("world", normal), ("local", local)):
                        dot = float(np.clip(np.dot(value, record[f"last_{frame}_normal"]), -1., 1.))
                        name = f"minimum_successive_{frame}_normal_dot"
                        record[name] = min(record[name], dot)
                        record[f"{frame}_normal_flips"] += int(dot < 0.)
                        if dot < 0:
                            # Count flips only as loaded if both observed endpoints carry load.
                            load = min(force, record["last_normal_force_n"])
                            field = f"maximum_normal_force_at_{frame}_flip_n"
                            record[field] = max(record[field], load)
                            record[f"{frame}_flips_above_1mn"] += int(load > .001)
                record["samples"] += 1
                record["maximum_penetration_m"] = max(record["maximum_penetration_m"], depth)
                record["last_time"] = float(data.time)
                record["last_world_normal"] = normal.tolist()
                record["last_local_normal"] = local.tolist()
                record["last_normal_force_n"] = force
                record["maximum_normal_force_n"] = max(record["maximum_normal_force_n"], force)
            next_sample = float(data.time) + sample_seconds
        if data.time - start_time >= seconds:
            break
        mujoco.mj_step(model, data)
        steps += 1
        if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
            raise RuntimeError("Non-finite physics or MuJoCo warning during hold")
    wall = time.perf_counter() - started
    return {
        "model": str(model_path.resolve()), "state": str(state_path.resolve()),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "state_sha256": hashlib.sha256(state_path.read_bytes()).hexdigest(),
        "profile": profile, "mujoco_version": mujoco.__version__,
        "scope": "saved robot-in-pile hold, fixed saved controls; not active grasp or drop throughput",
        "simulated_seconds": float(data.time - start_time), "wall_seconds": wall,
        "simulated_seconds_per_wall_second": float(data.time - start_time) / wall,
        "steps": steps, "timestep": float(model.opt.timestep), "collision_geoms": int(np.count_nonzero(
            model.geom_contype | model.geom_conaffinity)),
        "options": {name: float(getattr(model.opt, name)) for name in (
            "cone", "impratio", "integrator", "noslip_iterations", "iterations", "enableflags")},
        "pieces": [{
            "body": model.body(b).name, "final_translation_m": float(translation[i]),
            "final_rotation_rad": float(rotation[i]), "maximum_translation_m": float(max_translation[i]),
            "maximum_rotation_rad": float(max_rotation[i]),
        } for i, b in enumerate(bodies)], "trace": trace,
        "contact_diagnostics": list(contacts.values()), "sample_seconds": sample_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pile", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="baseline")
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--sample-seconds", type=float, default=.1)
    parser.add_argument("--contact-body", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a new versioned result path")
    result = benchmark(args.pile / "model.mjb",
                       args.state or args.pile / "integration_state.json",
                       seconds=args.seconds, profile=args.profile,
                       sample_seconds=args.sample_seconds, contact_bodies=tuple(args.contact_body))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
