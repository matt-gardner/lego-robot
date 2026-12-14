"""Profiling must intercept the callable actually imported by the trainer."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def test_entity_attach_fingerprint_hooks_trainer_alias_not_only_definition(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    profile = importlib.import_module("profile_rust_combined_training")
    monkeypatch.setitem(sys.modules, "legophys", SimpleNamespace(__version__="0.4.0"))
    calls = []
    def attach(policy, config):
        calls.append("attached")
    monkeypatch.setattr(profile.supervised, "attach_entity_modules", attach)
    policy = SimpleNamespace(model=SimpleNamespace(
        action_out_proj=torch.nn.Linear(6, 6),
        history_motion_proj=torch.nn.Sequential(torch.nn.Linear(12, 4)),
        entity_numeric_proj=torch.nn.Sequential(torch.nn.Linear(11, 4))))
    def fake_training_run(args):
        args.output.mkdir()
        profile.trainer.attach_entity_modules(policy, None)
    monkeypatch.setattr(profile.trainer, "run", fake_training_run)
    args = SimpleNamespace(output=tmp_path/"profile", mode="baseline", sampler_detail=False,
                           reference_initial_run=None, render_repeat_probe=False, vision_parity_probes=False)
    profile.run(args)
    assert calls == ["attached"]
    result = json.loads((args.output/"combined_profile.json").read_text())
    assert set(result["initial_parameter_sha256"]) == {"action_out_proj", "history_motion_proj", "entity_numeric_proj"}
    assert all(len(value) == 64 for value in result["initial_parameter_sha256"].values())
    assert any(event["stage"] == "entity_module_attach_startup" for event in result["events"])
