"""CPU-only normalization provenance/domain audit of a completed benchmark run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj

from so101.rust_state_dataset import RustStateCorpus, LIMITED_SCOPE, load_json
from so101.rust_training_domain import source_rows, domain_report


def run(args):
    root = Path(__file__).resolve().parents[1]/"outputs"
    output = args.output.resolve()
    if not args.benchmark_only_allow_unadmitted or not output.is_relative_to(root) or output == root:
        raise ValueError("Explicit benchmark-only opt-in and repository outputs/<fresh-run> required")
    corpus = RustStateCorpus(args.manifest, args.manifest_sha256, scope=LIMITED_SCOPE)
    corpus.require_train_validation()
    log = load_json(args.run_log)
    if (log["status"] != "completed" or log["preflight"]["physical_manifest_sha256"] != corpus.manifest_sha256
            or log["benchmark_only"] is not True or log["admitted"] is not False):
        raise ValueError("Completed run/physical source identity or benchmark scope mismatch")
    rows, names, limits = source_rows(corpus, args.data_root)
    result = domain_report(rows["train"], rows["validation"], log["preflight"]["normalization_train_only"], joint_names=names)
    result.update(benchmark_only=True, admitted=False, physical_manifest_sha256=corpus.manifest_sha256,
                  source_run_log=str(args.run_log.resolve()), positive_families={
                      split: sorted({corpus._positive(eid)["family_id"] for eid in corpus.positives[split]})
                      for split in ("train", "validation")}, compiled_joint_limits_rad=limits.tolist(),
                  physics_steps=0, optimizer_updates=0, scope=LIMITED_SCOPE)
    output.mkdir(parents=True, exist_ok=False)
    (output/"domain_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"normalization_exact_train_only": result["normalization_exact_train_only"],
                      "action_validation_max_abs_z": result["domains"]["action"]["validation_max_abs_z"],
                      "action_train_constant_columns": result["domains"]["action"]["train_constant_columns"],
                      "scope": result["scope"], "admission_or_readiness_gate": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden in CPU domain audit")):
        run(parser.parse_args())
