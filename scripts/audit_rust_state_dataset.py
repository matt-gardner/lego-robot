"""CPU-only pinned manifest audit; no renderer, optimizer, native reset or admission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from so101.rust_state_dataset import RustStateCorpus, LIMITED_SCOPE


def run(args):
    root = Path(__file__).resolve().parents[1]/"outputs"
    output = args.output.resolve()
    if not args.benchmark_only_allow_unadmitted or not output.is_relative_to(root) or output == root:
        raise ValueError("Benchmark-only audit output must be a new repository outputs/<run> directory")
    # Audit first: never create nominally usable output from a bad manifest.
    corpus = RustStateCorpus(args.manifest, args.manifest_sha256, scope=args.scope)
    output.mkdir(parents=True, exist_ok=False)
    result = {**corpus.summary, "status": "audit-only", "training_launched": False,
              "task_learning_claim": False, "source_manifest": str(args.manifest.resolve())}
    try:
        corpus.require_train_validation()
        result["train_validation_gate"] = "passed for stated LIMITED benchmark scope only; no admission"
    except ValueError as error:
        result["train_validation_gate"] = str(error)
        result["status"] = "blocked"
    (output/"benchmark_only.json").write_text(json.dumps({"benchmark_only": True, "admitted": False})+"\n")
    (output/"state_dataset_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    return 2 if result["status"] == "blocked" else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--scope", choices=[LIMITED_SCOPE, "unsupported_lift", "full_grasp"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    raise SystemExit(run(parser.parse_args()))
