"""IMAGE-FREE, PLUMBING-ONLY four-command state smoke trainer.

Reads the parent-qualified union inventory, resolves each command's immutable
consumer contract, verifies pinned hashes, and packages every sample through the
published adapter so101.behavior_live_input.package_sample. The model consumes
ONLY public_actor_payload numeric fields (joint positions, joint velocities,
previous commands) and the frozen public command phrase; it predicts the
adapter's supervision.action_targets_rad (50x6). private_render_requests and
reference_metadata are never read by the model.

Not SmolVLA, no RGB, no admission, no controller-quality claim. Original splits
only; no re-split.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from so101.behavior_live_input import package_sample, validate_public_actor_payload

LABEL = "IMAGE-FREE PLUMBING-ONLY state smoke; not SmolVLA, not admission, not controller quality"
ROOT = Path("/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2")
PHRASES = ("view", "grasp", "place", "push")
# Single-world checkpoints do not record a command folder; fixed by their phrase.
SEED102 = {("view102103-checkpoint007", "seed-102"): ("seed-102", "command-001"),
           ("view102103-checkpoint007", "seed-103"): ("seed-103", "command-001"),
           ("view101-checkpoint003", "seed-101"): ("seed-101", "command-001"),
           ("grasp102-checkpoint008", "seed-102"): ("seed-102", "command-002"),
           ("place102-checkpoint009", "seed-102"): ("seed-102", "command-003"),
           ("push102-segment003-checkpoint011", "seed-102"): ("seed-102-segment003", "command-001")}


def _pinned(path, sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"hash mismatch: {path}")
    return raw


def resolve(row):
    world, folder = SEED102.get((row["source_validation"], row["world"]), (row["world"], row["command"]))
    base = ROOT / world / folder
    for name in ("consumer-contract-v1", "consumer-contract"):
        if (base / name / "contract.json").is_file():
            return ROOT / world, base, base / name
    return ROOT / world, base, None


def load_command(row):
    world_dir, base, cdir = resolve(row)
    if cdir is None:
        return None, {"reason": "no consumer contract (no samples defined)"}
    contract = json.loads((cdir / "contract.json").read_text())
    qual = json.loads(_pinned(base / "qualification.json", contract["qualification"]["sha256"]))
    if row["qualification_sha256"] and contract["qualification"]["sha256"] != row["qualification_sha256"]:
        raise ValueError(f"qualification sha differs from parent validation: {base}")
    if row["contract_samples_sha256"] and contract["samples"]["sha256"] != row["contract_samples_sha256"]:
        # parent recorded the contract.json sha for some packets; accept either pin
        if hashlib.sha256((cdir / "contract.json").read_bytes()).hexdigest() != row["contract_samples_sha256"]:
            raise ValueError(f"contract sha differs from parent validation: {cdir}")
    record = json.loads(_pinned(base / "command.json", contract["command"]["sha256"]))
    scene = json.loads(_pinned(world_dir / "scene.json", contract["source_scene"]["sha256"]))
    if record["command"]["phrase"] != row["phrase"] or qual["status"] != row["status"]:
        raise ValueError(f"phrase/status mismatch: {base}")
    if scene["frozen_family_split"] != row["split"]:
        raise ValueError(f"split mismatch: {base}")
    samples = [json.loads(l) for l in _pinned(cdir / contract["samples"]["path"], contract["samples"]["sha256"]).splitlines()]
    source = []
    for info in qual["source_frames"]:
        source.extend(json.loads(l) for l in _pinned(world_dir / info["path"], info["sha256"]).splitlines())
    packaged = [package_sample(s, source, frozen_command=record["command"], family_id=scene["family_id"],
                               split=scene["frozen_family_split"]) for s in samples]
    return packaged, {"contract": str(cdir), "samples": len(packaged)}


def features(public):
    """ONLY public actor fields. Raises if anything private is present."""
    validate_public_actor_payload(public)
    phrase = public["command"]["phrase"]
    x = np.concatenate([np.ravel(public["joint_positions_rad"]), np.ravel(public["joint_velocities_rad_s"]),
                        np.ravel(public["previous_commands_rad"]),
                        [1. if phrase == p else 0. for p in PHRASES]]).astype(np.float32)
    return x


def build(union_path):
    union = json.loads(Path(union_path).read_text())
    data = {"train": [], "validation": []}
    ledger = []
    for row in union["rows"]:
        packaged, info = load_command(row)
        ledger.append({k: row[k] for k in ("world", "command", "phrase", "status", "split")} | info)
        if packaged is None:
            continue
        for p in packaged:
            y = np.asarray(p["supervision"]["action_targets_rad"], np.float32).ravel()
            data[row["split"]].append((features(p["public_actor_payload"]), y, row["phrase"],
                                       f"{row['world']}/{row['command']}"))
    return data, ledger


def train(data, *, steps=400, seed=0, lr=1e-3):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    X = np.stack([d[0] for d in data["train"]]); Y = np.stack([d[1] for d in data["train"]])
    mx, sx = X.mean(0), X.std(0) + 1e-6
    my, sy = Y.mean(0), Y.std(0) + 1e-6
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xn, Yn = t((X - mx) / sx), t((Y - my) / sy)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
                                torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, Y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for step in range(steps):
        idx = torch.randint(0, len(Xn), (min(32, len(Xn)),))
        loss = torch.nn.functional.mse_loss(model(Xn[idx]), Yn[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                curve.append({"step": step, "train_full_mse_normalized": float(torch.nn.functional.mse_loss(model(Xn), Yn))})

    def evaluate(rows):
        # Fixed evaluation, train-only normalization; reports raw-radian error too.
        if not rows:
            return None
        Xe = t((np.stack([r[0] for r in rows]) - mx) / sx)
        Ye = np.stack([r[1] for r in rows])
        with torch.no_grad():
            pred = model(Xe).numpy() * sy + my
        base = np.broadcast_to(my, Ye.shape)  # train-mean baseline
        raw = np.stack([r[0] for r in rows])
        repeat_cmd = np.tile(raw[:, 66:72], 50)   # last previous command, held 50 steps
        hold_q = np.tile(raw[:, 18:24], 50)       # current joints, held 50 steps
        return {"rows": len(rows), "commands": sorted({r[3] for r in rows}), "phrases": sorted({r[2] for r in rows}),
                "mse_normalized": float((((pred - Ye) / sy) ** 2).mean()),
                "mae_rad": float(np.abs(pred - Ye).mean()),
                "train_mean_baseline_mae_rad": float(np.abs(base - Ye).mean()),
                "repeat_last_command_baseline_mae_rad": float(np.abs(repeat_cmd - Ye).mean()),
                "hold_current_joints_baseline_mae_rad": float(np.abs(hold_q - Ye).mean()),
                "per_phrase_mae_rad": {ph: {"model": float(np.abs(pred[m] - Ye[m]).mean()),
                                            "repeat_last_command": float(np.abs(repeat_cmd[m] - Ye[m]).mean())}
                                       for ph in PHRASES if (m := np.array([r[2] == ph for r in rows])).any()}}
    weights = {f"w{i}": layer.weight.detach().numpy().copy() for i, layer in enumerate(model) if hasattr(layer, "weight")}
    weights |= {f"b{i}": layer.bias.detach().numpy().copy() for i, layer in enumerate(model) if hasattr(layer, "bias")}
    weights |= {"mx": mx, "sx": sx, "my": my, "sy": sy}
    return {"label": LABEL, "steps": steps, "seed": seed, "lr": lr, "feature_dim": int(X.shape[1]),
            "_weights": weights,
            "curve": curve, "train_eval": evaluate(data["train"]), "heldout_eval": evaluate(data["validation"]),
            "heldout_coverage_note": "Original splits: held-out = ONE view trajectory only (seed-103). "
                                     "No held-out grasp/place/push."}
