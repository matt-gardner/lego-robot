"""Build a versioned experimental solid catalog without modifying its source."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import mujoco

from so101.layered_collision import convert
from so101.pile_pool import atomic_json


PRIORITY_PARTS = ("3020", "3039", "3700", "3062b", "3068b", "4070", "3001")


def _convert_one(arguments):
    source, output, entry, limits = arguments
    started = time.monotonic()
    record = {key: entry[key] for key in
              ("part_id", "description", "family", "authors", "licenses", "source_dependencies")
              if key in entry}
    record["source_status"] = entry["status"]
    record["source_mjcf"] = entry["mjcf"]
    destination = Path(output) / "parts" / entry["part_id"]
    try:
        source_path = Path(source) / entry["mjcf"]
        if not source_path.is_file():
            raise ValueError("Referenced source MJCF template is missing")
        if "geometry" not in entry or "physics" not in entry:
            raise ValueError("Source template lacks original geometry/physics metadata")
        if entry["geometry"]["visual_triangles"] > limits["triangles"]:
            raise ValueError(f"Source triangle budget exceeded: > {limits['triangles']}")
        record["attempts"] = []
        previous_candidate = None
        for index, height in enumerate((.0002, .0001, .00005), 1):
            trial = destination / f"attempt-{index}"
            result = convert(source_path, trial,
                             maximum_slice_height_m=height,
                             maximum_solids=limits["solids"], maximum_layers=limits["layers"])
            if previous_candidate is not None:
                previous_candidate.unlink()
            previous_candidate = trial / "part.xml"
            fidelity = result["sections"]["fidelity"]
            failures = []
            if fidelity["sampled_maximum_boundary_error_m"] > limits["boundary_error_m"]:
                failures.append("Sampled section boundary error exceeds publication threshold")
            if fidelity["relative_volume_error"] > limits["relative_volume_error"]:
                failures.append("Sampled reference volume error exceeds publication threshold")
            if any(sample["source"] != sample["solid"] for sample in fidelity["sampled_hole_counts"]):
                failures.append("Sampled cavity/hole count changes between source and solids")
            record["attempts"].append({
                "maximum_slice_height_m": height,
                "solid_count": result["collision_geoms_after"],
                "sampled_boundary_error_m": fidelity["sampled_maximum_boundary_error_m"],
                "relative_volume_error": fidelity["relative_volume_error"], "failures": failures})
            record.update(
                solid_count=result["collision_geoms_after"],
                original_geom_count=result["collision_geoms_before"],
                geom_count_ratio=result["collision_geoms_after"] / result["collision_geoms_before"],
                source_template_sha256=result["source_sha256"], sections=result["sections"],
                candidate_mjcf=previous_candidate.relative_to(output).as_posix())
            if not failures:
                shutil.copyfile(previous_candidate, destination / "part.xml")
                shutil.copyfile(trial / "decomposition.json", destination / "decomposition.json")
                record["candidate_mjcf"] = (destination / "part.xml").relative_to(output).as_posix()
                previous_candidate.unlink()
                break
            if result["sections"]["exact_prismatic_layers"]:
                raise ValueError("; ".join(failures))
        else:
            raise ValueError("; ".join(failures))
        record.update(
            status="converted-exact" if result["sections"]["exact_prismatic_layers"]
            else "converted-approximate",
            mjcf=record["candidate_mjcf"], geometry=entry["geometry"], physics=entry["physics"],
            model_sha256=hashlib.sha256((destination / "part.xml").read_bytes()).hexdigest())
        record["geometry"] = {**entry["geometry"], "collision_method": "section-convex-solids-v1",
                              "collision_geom_count": record["solid_count"]}
    except (ValueError, RuntimeError, mujoco.FatalError, ET.ParseError, IndexError) as error:
        record.update(status="unsupported", reason=str(error), exception=type(error).__name__)
    record["wall_seconds"] = time.monotonic() - started
    return record


def build(catalog: Path, output: Path, *, timeout_seconds: float = 90.,
          part_ids: list[str] | None = None, resume: bool = False):
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and not output.exists():
        raise FileNotFoundError(output)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Per-part timeout must be positive")
    source = json.loads(catalog.read_text())
    entries = source["parts"]
    if part_ids is not None:
        selected = set(part_ids)
        entries = [entry for entry in entries if entry["part_id"] in selected]
        missing = selected - {entry["part_id"] for entry in entries}
        if missing:
            raise ValueError(f"Unknown part ids: {sorted(missing)}")
    for entry in entries:
        part = entry["part_id"]
        if Path(part).name != part or part in (".", ".."):
            raise ValueError(f"Unsafe part id: {part}")
        if entry.get("mjcf") and not (catalog.parent / entry["mjcf"]).resolve().is_relative_to(
                catalog.parent.resolve()):
            raise ValueError(f"Source template leaves the catalog: {part}")
    output.mkdir(parents=True, exist_ok=resume)
    (output / "receipts").mkdir(exist_ok=resume)
    limits = {"triangles": 50000, "solids": 4000, "layers": 512,
              "boundary_error_m": .0001, "relative_volume_error": .01}
    configuration = {
        "catalog_id": output.name, "status": "experimental-not-production",
        "source_catalog": str(catalog.resolve()),
        "source_catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "source": source["source"], "method": "section-convex-solids-v1",
        "limits": limits, "per_part_timeout_seconds": timeout_seconds,
        "selected_part_ids": sorted(part_ids) if part_ids is not None else None,
        "workers": 1, "mujoco_version": mujoco.__version__,
        "converter_sha256": hashlib.sha256(b"\0".join(
            Path(__file__).with_name(name).read_bytes() for name in
            ("solid_collision_catalog.py", "layered_collision.py", "solid_collision.py",
             "coplanar_collision.py"))).hexdigest(),
        "limitations": [
            "Converted means geometry compiled and sampled section checks passed, not physics qualification",
            "Nonprismatic midpoint slabs are approximate; sampled thresholds are not certified bounds",
            "Entries without an existing template are listed explicitly, not synthesized",
            "Original explicit mass and inertia retained; source qualification failures remain visible",
            "Original author/license/dependency attribution is retained on converted and rejected templates",
        ]}
    prior_wall_seconds = 0.
    if resume:
        previous = json.loads((output / "configuration.json").read_text())
        if previous != configuration:
            raise ValueError("Resume configuration/source/converter changed; use a new version")
        status_path = output / "status.json"
        if status_path.exists():
            previous_status = json.loads(status_path.read_text())
            if previous_status["status"] == "complete":
                return json.loads((output / "catalog.json").read_text())
            prior_wall_seconds = previous_status["wall_seconds"]
    else:
        atomic_json(output / "configuration.json", configuration)
    records = [{
        "part_id": entry["part_id"], "description": entry["description"],
        "source_status": entry["status"], "status": "unsupported",
        "reason": "No converted source MJCF template exists"} for entry in entries if not entry.get("mjcf")]
    atomic_json(output / "unsupported-no-template.json", records)
    templates = [entry for entry in entries if entry.get("mjcf")]
    priority = {part: index for index, part in enumerate(PRIORITY_PARTS)}
    templates.sort(key=lambda entry: (priority.get(entry["part_id"], len(priority)), entry["part_id"]))
    context = multiprocessing.get_context("spawn")
    pool = context.Pool(1, maxtasksperchild=50)
    started = time.monotonic()
    try:
        for index, entry in enumerate(templates):
            receipt_path = output / "receipts" / f"{entry['part_id']}.json"
            if resume and receipt_path.exists():
                records.append(json.loads(receipt_path.read_text()))
                continue
            destination = output / "parts" / entry["part_id"]
            if resume and destination.exists():
                raise ValueError(f"Unfinished part directory requires inspection before resume: {destination}")
            result = pool.apply_async(_convert_one,
                                      ((str(catalog.parent), str(output), entry, limits),))
            try:
                record = result.get(timeout_seconds)
            except multiprocessing.TimeoutError:
                pool.terminate()
                pool.join()
                pool = context.Pool(1, maxtasksperchild=50)
                record = {"part_id": entry["part_id"], "description": entry["description"],
                          "source_status": entry["status"], "status": "timeout",
                          "reason": "Per-part wall budget exceeded or native worker exited",
                          "wall_seconds": timeout_seconds}
            records.append(record)
            atomic_json(receipt_path, record)
            status = {"status": "building", "templates_complete": index + 1,
                      "templates_total": len(templates), "last_part": entry["part_id"],
                      "counts": dict(Counter(record["status"] for record in records)),
                      "wall_seconds": prior_wall_seconds + time.monotonic() - started}
            atomic_json(output / "status.json", status)
            print(json.dumps({**status, "last_result": record["status"],
                              "reason": record.get("reason")}), flush=True)
    finally:
        pool.terminate()
        pool.join()
    manifest = {**configuration, "schema_version": 1, "parts": records,
                "counts": dict(Counter(record["status"] for record in records)),
                "wall_seconds": prior_wall_seconds + time.monotonic() - started}
    atomic_json(output / "catalog.json", manifest)
    atomic_json(output / "status.json", {"status": "complete", "counts": manifest["counts"],
                                        "wall_seconds": manifest["wall_seconds"]})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=90.)
    parser.add_argument("--parts", nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    build(args.catalog, args.output, timeout_seconds=args.timeout_seconds, part_ids=args.parts,
          resume=args.resume)


if __name__ == "__main__":
    main()
