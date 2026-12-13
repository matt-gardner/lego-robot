"""Paired fresh-generation admission benchmark, sharing each exact airborne drop."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import mujoco
import numpy as np

from so101 import catalog_sim, pile_task_generator
from so101.benchmark_pile_physics import benchmark
from so101.lego_scene import capture_scene_state, restore_scene
from so101.pile_pool import atomic_json


def run_case(arguments: tuple[str, str, str, int, int, int]) -> dict:
    catalog, model_root, output, seed, count, sequence = arguments
    directory = Path(output) / f"count_{count:03d}_sequence_{sequence:04d}"
    directory.mkdir(exist_ok=False)
    receipt = {"seed": seed, "count": count, "sequence": sequence, "status": "running",
               "pid": os.getpid(), "pairing": "identical saved post-drop integration state"}
    atomic_json(directory / "case.json", receipt)
    original_settle = catalog_sim.settle_data
    phase = "legacy"
    started = time.monotonic()
    capture_wall = 0.
    initial = {}

    def measured_settle(model, data, xml, plan, **kwargs):
        nonlocal capture_wall
        receipt[phase] = {"status": "settling", "pre_settle_wall_seconds": time.monotonic() - started,
                          "post_drop_simulation_seconds": float(data.time)}
        if phase == "legacy":
            capture_started = time.monotonic()
            initial.update(xml=xml, plan=json.loads(json.dumps(plan)),
                           state=capture_scene_state(model, data, xml, plan, status="post-drop"))
            mujoco.mj_saveModel(model, str(directory / "post_drop.mjb"))
            (directory / "post_drop.xml").write_text(xml)
            atomic_json(directory / "post_drop_state.json", initial["state"])
            atomic_json(directory / "post_drop_plan.json", initial["plan"])
            capture_wall = time.monotonic() - capture_started
        atomic_json(directory / "case.json", receipt)
        settle_started = time.monotonic()
        try:
            result = original_settle(model, data, xml, plan, **kwargs)
        except ValueError as error:
            receipt[phase].update(status="settle_rejected", reason=str(error))
            raise
        else:
            receipt[phase].update(status="settled", stationarity=result[2]["stationarity"],
                                  final_simulation_seconds=float(data.time))
            return result
        finally:
            receipt[phase]["settle_wall_seconds"] = time.monotonic() - settle_started
            atomic_json(directory / "case.json", receipt)

    def replay_drop(sim):
        model = mujoco.MjModel.from_binary_path(str(directory / "post_drop.mjb"))
        data = mujoco.MjData(model)
        restore_scene(model, data, initial["state"], initial["xml"])
        sim.model, sim.data, sim.xml = model, data, initial["xml"]
        sim.plan.clear()
        sim.plan.update(json.loads(json.dumps(initial["plan"])))

    def generate(strict):
        nonlocal started
        started = time.monotonic()
        try:
            pile_task_generator.generate_scene(
                Path(catalog), directory / phase, seed=seed, sequence=sequence,
                count=count, color_mode="many", model_root=Path(model_root),
                airborne=True, full_catalog=True, obstacles=True, strict_settling=strict)
        except ValueError as error:
            if not (pile_task_generator.candidate_rejection(error)
                    or str(error).startswith("Settled scene contact penetration exceeded limit:")):
                raise
            receipt.setdefault(phase, {})
            receipt[phase].update(admitted=False, rejection=str(error))
        else:
            receipt[phase]["admitted"] = True
        receipt[phase]["generation_wall_seconds"] = (
            time.monotonic() - started - (capture_wall if phase == "legacy" else 0.))
        atomic_json(directory / "case.json", receipt)

    with patch.object(catalog_sim, "settle_data", measured_settle):
        generate(False)
        if initial:
            phase = "strict"
            with patch.object(pile_task_generator, "drop_pieces_airborne", replay_drop):
                generate(True)
        else:
            receipt["strict"] = {"admitted": False, "status": "shared_drop_rejected",
                                 "rejection": receipt["legacy"]["rejection"]}
    if initial:
        legacy = receipt["legacy"]
        strict = receipt["strict"]
        # Strict replay avoids duplicate dropping; reconstruct comparable fresh-generation cost.
        strict["paired_fresh_generation_wall_seconds"] = (
            legacy["pre_settle_wall_seconds"] + strict["generation_wall_seconds"]
            - strict["pre_settle_wall_seconds"])
    if (receipt["legacy"].get("admitted")
            and receipt["strict"].get("status") == "settle_rejected"):
        receipt["status"] = "measuring_legacy_drift"
        atomic_json(directory / "case.json", receipt)
        drift = benchmark(directory / "legacy/model.mjb",
                          directory / "legacy/integration_state.json")
        atomic_json(directory / "legacy_drift.json", drift)
        translations = np.array([piece["maximum_translation_m"] for piece in drift["pieces"]])
        receipt["legacy_drift"] = {
            "maximum_translation_m": float(max(translations)),
            "maximum_rotation_rad": max(p["maximum_rotation_rad"] for p in drift["pieces"]),
            "pieces_above_threshold": {str(limit): int(np.count_nonzero(translations > limit))
                                       for limit in (.0001, .001, .005)},
            "hold_wall_seconds": drift["wall_seconds"],
        }
    receipt.update(status="complete")
    atomic_json(directory / "case.json", receipt)
    return receipt


def summary(root: Path) -> dict:
    cases = [json.loads(path.read_text()) for path in sorted(root.glob("count_*/case.json"))]
    groups = {}
    for count in (20, 40, 60):
        selected = [case for case in cases if case["count"] == count and case["status"] == "complete"]
        group = {"complete_cases": len(selected)}
        for phase in ("legacy", "strict"):
            admitted = [case for case in selected if case[phase].get("admitted")]
            timed = [case[phase]["settle_wall_seconds"] for case in selected
                     if "settle_wall_seconds" in case[phase]]
            group[phase] = {
                "admitted": len(admitted), "attempted": len(selected),
                "pass_rate": len(admitted) / len(selected) if selected else None,
                "settle_attempted": len(timed),
                "settle_passed": sum(case[phase].get("status") == "settled" for case in selected),
                "median_settle_wall_seconds": float(np.median(timed)) if timed else None,
                "total_settle_wall_seconds": sum(timed),
            }
        paired_costs = [case["strict"]["settle_wall_seconds"] - case["legacy"]["settle_wall_seconds"]
                        for case in selected if "settle_wall_seconds" in case["strict"]
                        and "settle_wall_seconds" in case["legacy"]]
        group["median_additional_strict_settle_wall_seconds"] = (
            float(np.median(paired_costs)) if paired_costs else None)
        rejected = [case for case in selected if "legacy_drift" in case]
        pieces = []
        for case in rejected:
            path = root / f"count_{count:03d}_sequence_{case['sequence']:04d}/legacy_drift.json"
            pieces.extend(json.loads(path.read_text())["pieces"])
        translations = np.array([piece["maximum_translation_m"] for piece in pieces])
        rotations = np.array([piece["maximum_rotation_rad"] for piece in pieces])
        group["legacy_admitted_strict_settle_rejected"] = {
            "cases": len(rejected),
            "case_maximum_translations_m": [case["legacy_drift"]["maximum_translation_m"]
                                            for case in rejected],
            "pieces": len(pieces),
            "pieces_above_threshold": {str(limit): int(np.count_nonzero(translations > limit))
                                       for limit in (.0001, .001, .005)},
            "piece_translation_quantiles_m": {
                name: float(np.quantile(translations, quantile))
                for name, quantile in (("minimum", 0), ("median", .5), ("p90", .9), ("maximum", 1))
            } if len(pieces) else None,
            "piece_rotation_quantiles_rad": {
                name: float(np.quantile(rotations, quantile))
                for name, quantile in (("minimum", 0), ("median", .5), ("p90", .9), ("maximum", 1))
            } if len(pieces) else None,
        }
        groups[str(count)] = group
    return {"groups": groups, "cases": cases,
            "complete": sum(case["status"] == "complete" for case in cases)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--per-count", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.per_count <= 0 or not 1 <= args.workers <= min(2, max(1, (os.cpu_count() or 1) // 2)):
        parser.error("Use positive --per-count and at most two workers/half the host cores")
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "configuration.json", {
        "catalog": str(args.catalog.resolve()), "model_root": str(args.model_root.resolve()),
        "seed": args.seed, "per_count": args.per_count, "workers": args.workers,
        "mujoco_version": mujoco.__version__,
    })
    arguments = [
        (str(args.catalog.resolve()), str(args.model_root.resolve()), str(args.output.resolve()),
         args.seed, count, count * 100 + index)
        for index in range(args.per_count) for count in (20, 40, 60)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_case, argument) for argument in arguments]
        for future in as_completed(futures):
            case = future.result()
            atomic_json(args.output / "summary.json", summary(args.output))
            print(f"count={case['count']} sequence={case['sequence']} "
                  f"legacy={case['legacy']['admitted']} strict={case['strict']['admitted']}",
                  flush=True)


if __name__ == "__main__":
    main()
