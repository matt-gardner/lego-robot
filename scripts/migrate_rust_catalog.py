#!/usr/bin/env python3
"""Bounded resumable staging only; never updates a canonical catalog pointer."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

# Limit this command's numerical libraries, never modify host/global config.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from so101.rust_catalog import atomic_json, digest, inventory, staging_lock


def conversion_worker(catalog_root, entry, solid_root, destination, maximum_samples,
                      reconstruction_slice_m, memory_mb, source_primitive_material):
    import resource
    from so101.rust_catalog import convert_part
    try:
        limit = memory_mb*1024*1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        part = convert_part(catalog_root, entry, solid_root, maximum_samples=maximum_samples,
                            reconstruction_slice_m=reconstruction_slice_m,
                            source_primitive_material=source_primitive_material)
        atomic_json(destination, {"ok": True, "part": part})
    except Exception as error:
        atomic_json(destination, {"ok": False, "error": f"{type(error).__name__}: {error}"})


def convert_bounded(args, entry, reconstruct):
    temporary = args.output / f".worker-{entry['part_id']}.json"
    if temporary.exists():
        temporary.unlink()
    worker = multiprocessing.get_context("spawn").Process(target=conversion_worker, args=(
        args.catalog.parent, entry, args.solid_root, temporary, args.maximum_samples,
        args.slice_m if reconstruct else None, args.memory_mb, args.source_primitive_material))
    worker.start()
    worker.join(args.timeout_s)
    if worker.is_alive():
        worker.terminate()
        worker.join(5)
        if worker.is_alive():
            worker.kill()
            worker.join()
        return {"ok": False, "error": f"conversion exceeded {args.timeout_s}s wall budget"}
    if worker.exitcode != 0 or not temporary.is_file():
        return {"ok": False, "error": f"worker exited {worker.exitcode}; memory/crash budget failure"}
    try:
        return json.loads(temporary.read_text())
    finally:
        temporary.unlink()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--solid-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New staged release directory, not canonical")
    p.add_argument("--part", action="append", default=[])
    p.add_argument("--limit", type=int, default=6, help="Maximum parts processed, one at a time")
    p.add_argument("--maximum-samples", type=int, default=43)
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--rust-check", action="store_true", help="Pinned generic loader required; only geometry-pass parts")
    p.add_argument("--reconstruct", action="store_true", help="Enable bounded reconstruction for remaining canonical XMLs")
    p.add_argument("--source-primitive-material", action="store_true",
                   help="Opt in to pinned shell material references and guarded direct source-only recipes")
    p.add_argument("--slice-m", type=float, default=.00005)
    p.add_argument("--timeout-s", type=float, default=120.)
    p.add_argument("--memory-mb", type=int, default=2048)
    args = p.parse_args(argv)
    if args.limit < 0 or args.maximum_samples < 3 or args.timeout_s <= 0 or args.memory_mb < 512:
        p.error("require limit >= 0, samples >= 3, timeout > 0, memory >= 512 MiB")
    if args.output.resolve().is_relative_to(args.catalog.parent.resolve()):
        p.error("output must be outside canonical catalog")
    from so101 import rust_catalog
    from so101.lego_parts_catalog import catalog_read_lock
    config = {"converter_sha256": digest(rust_catalog.__file__), "driver_sha256": digest(__file__),
        "source_catalog_sha256": digest(args.catalog),
        "solid_catalog_sha256": digest(args.solid_root / "catalog.json"),
        "maximum_samples": args.maximum_samples, "reconstruct": args.reconstruct,
        "source_primitive_material": args.source_primitive_material,
        "slice_m": args.slice_m, "timeout_s": args.timeout_s, "memory_mb": args.memory_mb,
        "layered_collision_sha256": digest(Path(rust_catalog.__file__).with_name("layered_collision.py")),
        "dependencies": {key: importlib.metadata.version(key) for key in ("numpy", "scipy", "shapely", "mujoco")}}
    if args.rust_check:
        import legophys._native
        config["rust_engine_binary_sha256"] = digest(legophys._native.__file__)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    started = time.monotonic()
    with staging_lock(args.output), catalog_read_lock(args.catalog):
        configuration = args.output / "configuration.json"
        if configuration.exists():
            if json.loads(configuration.read_text()) != config:
                raise RuntimeError("immutable release configuration changed; choose new --output")
        else:
            atomic_json(configuration, config)
        coverage, entries = inventory(args.catalog, args.solid_root)
        selected = set(args.part)
        unknown = selected - entries.keys()
        if unknown:
            p.error(f"unknown part IDs: {sorted(unknown)}")
        processed = 0
        for row in coverage["parts"]:
            part_id = row["part_id"]
            row["source_only_eligible"] = bool(args.source_primitive_material and not row["canonical_xml"]
                                                and part_id in rust_catalog.SOURCE_ONLY_PARTS)
            if row["source_only_eligible"]:
                row.update({"migration_status": "pending", "reason": "guarded_direct_source_not_attempted"})
            row["reconstruction_eligible"] = bool(args.reconstruct and row["canonical_xml_present"])
            if row["reconstruction_eligible"] and not row["eligible"]:
                row.update({"migration_status": "pending", "reason": "bounded_source_reconstruction_not_attempted"})
            row.update({"source_reconstruction": "not_run", "geometry_faithfulness": "not_run",
                        "rust_import": "not_run", "physical_qualification": "not_run"})
            result_path = args.output / "receipts" / f"{part_id}.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if result.get("fingerprint") != fingerprint:
                    raise RuntimeError(f"stale receipt {result_path}")
                for key in ("asset", "rust_check", "preview"):
                    if result.get(key) and digest(args.output / result[key]) != result[key+"_sha256"]:
                        raise RuntimeError(f"staged {key} hash mismatch: {part_id}")
                row.update(result["coverage"])
                continue
            if args.inventory_only or not (row["eligible"] or row["reconstruction_eligible"] or row["source_only_eligible"]) or (selected and part_id not in selected) or processed >= args.limit:
                continue
            processed += 1
            per_part = time.monotonic()
            outcome = convert_bounded(args, entries[part_id], reconstruct=not row["eligible"])
            if outcome["ok"]:
                part = outcome["part"]
                passed = part["validation"]["geometry"]["status"] == "passed_sampled"
                row.update({"migration_status": "geometry_checked" if passed else "geometry_failed",
                    "reason": "sampled_geometry_only_Rust_validation_pending" if passed else "; ".join(part["validation"]["geometry"]["failures"]),
                    "source_reconstruction": part["representation"]["method"],
                    "geometry_faithfulness": part["validation"]["geometry"]["status"],
                    "material_reference": part["validation"].get("material_reference", {}).get("method", "raw_canonical_surface_sections"),
                    "raw_surface_comparison": part["validation"].get("raw_surface_comparison", part["validation"]["geometry"])["status"]})
                asset = f"parts/{part_id}/part.json"
                atomic_json(args.output / asset, part)
                result = {"fingerprint": fingerprint, "asset": asset, "asset_sha256": digest(args.output / asset)}
                if args.rust_check and passed:
                    try:
                        check = rust_catalog.rust_drop_check(part)
                    except Exception as error:
                        check = {"import_status": "failed", "drop_status": "not_run", "error": str(error)}
                    check["part_manifest_sha256"] = result["asset_sha256"]
                    check_path = f"parts/{part_id}/rust-check.json"
                    atomic_json(args.output / check_path, check)
                    result.update({"rust_check": check_path, "rust_check_sha256": digest(args.output / check_path)})
                    row.update({"rust_import": check["import_status"],
                        "physical_qualification": "low_energy_upright_drop_"+check["drop_status"],
                        "reason": ("sampled_geometry_and_Rust_upright_drop_passed; not_general_physics_qualification"
                                   if check["drop_status"] == "passed" else "Rust_upright_drop_"+check["drop_status"]+"; see rust-check.json"),
                        "migration_status": "staged_checked" if check["drop_status"] == "passed" else "rust_check_failed"})
                if args.preview and len(part["shapes"]) <= 500:
                    preview = f"parts/{part_id}/preview.png"
                    rust_catalog.render_preview(part, args.output / preview)
                    result.update({"preview": preview, "preview_sha256": digest(args.output / preview)})
                elif args.preview:
                    row["preview_status"] = "skipped: exceeds 500-cell CPU preview budget"
            else:
                row.update({"migration_status": "unsupported", "reason": outcome["error"],
                            "source_reconstruction": "failed"})
                result = {"fingerprint": fingerprint}
            result.update({"coverage": dict(row), "wall_seconds": time.monotonic()-per_part})
            atomic_json(result_path, result)
            print(f"{part_id}: {row['migration_status']}: {row['reason']}", flush=True)
        if digest(args.catalog) != config["source_catalog_sha256"]:
            raise RuntimeError("canonical manifest changed during staged conversion")
        coverage.update({"configuration_fingerprint": fingerprint,
            "migration_status_counts": dict(Counter(r["migration_status"] for r in coverage["parts"])),
            "reconstruction_eligible": sum(r["reconstruction_eligible"] for r in coverage["parts"]),
            "canonical_pointer_changed": False,
            "scope": "All unique catalog IDs inventoried; only explicit bounded candidates attempted. No full native Rust rebuild claim.",
            "limitations": ["Historical MuJoCo verification is not Rust qualification",
                "Sampled geometry checks are not complete topology or clutch proofs",
                "Native arbitrary annular tubes unsupported; cavity-preserving convex fallback only"],
            "last_invocation_processed": processed, "last_invocation_wall_seconds": time.monotonic()-started})
        atomic_json(args.output / "coverage.json", coverage)
        print(json.dumps({k:v for k,v in coverage.items() if k != "parts"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
