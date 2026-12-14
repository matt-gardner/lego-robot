"""CPU summary of actual combined-run A/B timing; never sums parent/child stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from so101.combined_training_profile import summarize, compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]/"outputs"
    if not args.output.resolve().is_relative_to(root):
        raise ValueError("Benchmark profile summaries stay inside repository outputs/")
    baselines = [summarize(json.loads(path.read_text())) for path in args.baseline]
    candidates = [summarize(json.loads(path.read_text())) for path in args.candidate]
    result = {"plain_english": "Observed sampler savings with unchanged action math; Rust narrowphase remains dominant. Whole-run variability and proof cost are separate.",
              "primary_warmup_excluded": 2, "comparison": compare(baselines, candidates),
              "baselines": baselines, "candidates": candidates,
              "settled_contact_secondary_population": {"predeclared_after_baseline_native_attribution": True,
                  "warmup_train_decisions_excluded": 6,
                  "baselines": [summarize(json.loads(path.read_text()), warmup_decisions=6) for path in args.baseline],
                  "candidates": [summarize(json.loads(path.read_text()), warmup_decisions=6) for path in args.candidate]},
              "input_paths": {"baselines": [str(p) for p in args.baseline], "candidates": [str(p) for p in args.candidate]},
              "benchmark_only": True, "task_learning_claim": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result["comparison"], indent=2))
