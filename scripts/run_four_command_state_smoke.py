"""Run the IMAGE-FREE PLUMBING-ONLY four-command CPU smoke and write a labelled report."""
import argparse
import hashlib
import json
from pathlib import Path

from so101 import four_command_state_smoke as s

ap = argparse.ArgumentParser()
ap.add_argument("--union", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
data, ledger = s.build(a.union)
result = s.train(data, steps=a.steps, seed=a.seed)
import numpy as np
weights = result.pop("_weights")
npz = a.output.with_suffix(".weights.npz")
np.savez(npz, **weights)
report = {"schema": "four-command-state-smoke-IMAGE-FREE-PLUMBING-ONLY-v1", "label": s.LABEL,
          "union": {"path": str(a.union), "sha256": hashlib.sha256(a.union.read_bytes()).hexdigest()},
          "model_inputs": "public_actor_payload joint_positions/velocities/previous_commands (4x6 each) + command phrase one-hot",
          "model_never_reads": ["private_render_requests", "reference_metadata", "RGB"],
          "rows": {k: len(v) for k, v in data.items()}, "ledger": ledger,
          "admitted": False, "controller_quality_claim": False, "gpu": False,
          "weights": {"path": str(npz), "sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}, **result}
a.output.write_text(json.dumps(report, indent=1))
print(json.dumps({k: report[k] for k in ("rows", "heldout_coverage_note")} |
                 {"first": result["curve"][0], "last": result["curve"][-1],
                  "train_eval": result["train_eval"], "heldout_eval": result["heldout_eval"]}, indent=1))
