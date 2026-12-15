#!/usr/bin/env python3
"""Bounded resumable staging only; never updates a canonical catalog pointer."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import subprocess
import os
from pathlib import Path
import sys
import time

# Limit this command's numerical libraries, never modify host/global config.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from so101.rust_catalog import atomic_json, digest, inventory, staging_lock


def apply_memory_limit(memory_mb, *, platform=None, setrlimit=None):
    """Cap worker address space; Darwin rejects finite RLIMIT_AS, so skip it there.

    Returns True when the limit was applied. A refused limit is never a part rejection.
    """
    import resource
    import sys
    platform = sys.platform if platform is None else platform
    setrlimit = resource.setrlimit if setrlimit is None else setrlimit
    limit = memory_mb*1024*1024
    try:
        setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        if platform != "darwin":
            raise
        return False
    return True


def conversion_worker(catalog_root, entry, solid_root, destination, maximum_samples,
                      reconstruction_slice_m, memory_mb, source_primitive_material, structural_family, hollow_shell_family,
                      stepped_shell_family, underside_pin_family, cut_ceiling_family, top_hollow_stud_family,
                      protruding_tube_family, scan, hollow_prism_family=False):
    import resource
    from so101.rust_catalog import convert_part, source_primitive_reference, structural_family_summary
    try:
        apply_memory_limit(memory_mb)
        if scan:
            reference = source_primitive_reference(catalog_root, entry, structural_family=True,
                                                   hollow_shell_family=hollow_shell_family, stepped_shell_family=stepped_shell_family,
                                                   underside_pin_family=underside_pin_family, cut_ceiling_family=cut_ceiling_family,
                                                   top_hollow_stud_family=top_hollow_stud_family,
                                                   protruding_tube_family=protruding_tube_family)
            summary = structural_family_summary(reference)
            for dependency in reference["source_dependencies"]:
                if digest(Path(catalog_root)/dependency["path"]) != dependency["sha256"]:
                    raise RuntimeError("source dependency changed during structural proof")
            atomic_json(destination, {"ok": True, "structure": summary})
        else:
            part = convert_part(catalog_root, entry, solid_root, maximum_samples=maximum_samples,
                                reconstruction_slice_m=reconstruction_slice_m,
                                source_primitive_material=source_primitive_material,
                                structural_family=structural_family, hollow_shell_family=hollow_shell_family,
                                stepped_shell_family=stepped_shell_family, underside_pin_family=underside_pin_family,
                                cut_ceiling_family=cut_ceiling_family, top_hollow_stud_family=top_hollow_stud_family,
                                protruding_tube_family=protruding_tube_family,
                                hollow_prism_family=hollow_prism_family)
            atomic_json(destination, {"ok": True, "part": part})
    except Exception as error:
        atomic_json(destination, {"ok": False, "error": f"{type(error).__name__}: {error}"})


def convert_bounded(args, entry, reconstruct, *, scan=False):
    """Direct exec is safe from parallel driver threads; require confirmed exit.

    multiprocessing children launched by concurrent driver threads were observed
    to write complete responses yet stall during exit/join. Never promote such
    a response as a pass. Keep resource/lifecycle failures and their raw files;
    direct subprocess execution avoids that shared multiprocessing lifecycle.
    """
    temporary = args.output / f".worker-{entry['part_id']}.json"
    request = args.output / f".worker-request-{entry['part_id']}.json"
    for path in (temporary, request):
        if path.exists():
            retained = args.output/"retained-workers"
            retained.mkdir(parents=True, exist_ok=True)
            path.replace(retained/f"{time.time_ns()}-{path.name}")
    atomic_json(request, {"catalog_root": str(args.catalog.parent), "entry": entry,
        "solid_root": str(args.solid_root), "destination": str(temporary), "maximum_samples": args.maximum_samples,
        "reconstruction_slice_m": args.slice_m if reconstruct else None, "memory_mb": args.memory_mb,
        "source_primitive_material": args.source_primitive_material, "structural_family": args.structural_family,
        "hollow_shell_family": args.hollow_shell_family, "stepped_shell_family": args.stepped_shell_family,
        "underside_pin_family": args.underside_pin_family, "cut_ceiling_family": args.cut_ceiling_family,
        "top_hollow_stud_family": args.top_hollow_stud_family,
        "protruding_tube_family": args.protruding_tube_family,
        "hollow_prism_family": getattr(args, "hollow_prism_family", False), "scan": scan})
    started = time.monotonic()
    worker = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--_conversion-worker", str(request)],
                              stdin=subprocess.DEVNULL)
    exceeded = False
    try:
        worker.wait(timeout=args.timeout_s)
    except subprocess.TimeoutExpired:
        exceeded = True
        worker.terminate()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
    evidence = {"transport": "subprocess_exec", "exitcode": worker.returncode,
        "response_written": temporary.is_file(), "wall_seconds": time.monotonic()-started}
    if exceeded or worker.returncode != 0 or not temporary.is_file():
        evidence.update({"request": request.name, "response": temporary.name if temporary.is_file() else None})
        reason = (f"worker process exceeded {args.timeout_s}s wall budget" if exceeded else
                  f"worker exited {worker.returncode}; memory/crash budget failure")
        return {"ok": False, "error": reason, "worker": evidence}
    try:
        result = json.loads(temporary.read_text())
        result["worker"] = evidence
        return result
    finally:
        temporary.unlink()
        request.unlink()


def scan_structural_families(args, entries, fingerprint, started):
    """All-closure inventory, followed by bounded structural proofs, never physics.

    Family keys group the resulting material geometry only. Original source,
    print, colour and license identities remain separate catalog entries.
    """
    from so101.rust_catalog import SourceClosureIndex
    index = SourceClosureIndex(args.catalog.parent)
    rows, pending = [], []
    source_entries = [entry for entry in entries.values() if not entry.get("mjcf")]
    for number, entry in enumerate(source_entries, 1):
        try:
            row = index.classify(entry, hollow_shell_family=args.hollow_shell_family,
                                 underside_pin_family=args.underside_pin_family, cut_ceiling_family=args.cut_ceiling_family,
                                 top_hollow_stud_family=args.top_hollow_stud_family)
        except Exception as error:
            row = {"part_id": entry["part_id"], "status": "closure_failed",
                   "reason": f"{type(error).__name__}: {error}"}
        rows.append(row)
        if row["status"] == "pending":
            pending.append((entry, row))
        if number % 2000 == 0:
            print(f"source closures inventoried: {number}/{len(source_entries)}", flush=True)

    def publish(phase):
        families = {}
        for row in rows:
            structure = row.get("structure")
            if structure:
                key = structure["physical_geometry_family_key"]
                family = families.setdefault(key, {"structure": structure, "entry_ids": []})
                family["entry_ids"].append(row["part_id"])
        report = {"schema": "rust-catalog-structural-scan-v1", "phase": phase,
            "worker_transport": "subprocess_exec",
            "hollow_shell_family": args.hollow_shell_family, "stepped_shell_family": args.stepped_shell_family,
            "underside_pin_family": args.underside_pin_family, "cut_ceiling_family": args.cut_ceiling_family,
            "top_hollow_stud_family": args.top_hollow_stud_family,
            "protruding_tube_family": args.protruding_tube_family,
            "configuration_fingerprint": fingerprint, "source_catalog_sha256": digest(args.catalog),
            "total_catalog_denominator": len(entries), "source_only_denominator": len(source_entries),
            "source_files_hashed": len(index.nodes), "source_dependency_sha256": {p: n["sha256"] for p, n in index.nodes.items()},
            "entry_status_counts": dict(Counter(r["status"] for r in rows)),
            "unsupported_reason_counts": dict(Counter(r["reason"] for r in rows if r["status"] not in ("pending", "structure_proved"))),
            "unique_physical_geometry_families": len(families), "families": families, "entries": rows,
            "rust_imports_checked": 0, "physics_checks_passed": 0, "canonical_pointer_changed": False,
            "wall_seconds": time.monotonic()-started,
            "limitations": ["Structural family proof is not sampled geometry or Rust physics qualification",
                "Family grouping ignores decoration but never merges source/appearance identity",
                "Family keys round coordinates to1pm for grouping only, not for acceptance",
                "Unsupported means outside this restricted shell/stud/tube grammar, not impossible to convert",
                "Actual-thickness sticker surfaces and TEXMAP appearance are not discarded"]}
        atomic_json(args.output/"structural-scan.json", report)
        print(json.dumps({k: report[k] for k in ("phase", "entry_status_counts", "unique_physical_geometry_families", "wall_seconds")}), flush=True)

    publish("all_closures_inventoried")
    with ThreadPoolExecutor(max_workers=args.scan_workers) as pool:
        futures = {}
        for entry, row in pending:
            receipt_path = args.output/"structural-receipts"/f"{entry['part_id']}.json"
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text())
                if receipt["fingerprint"] != fingerprint or receipt["closure_sha256"] != row["closure_sha256"]:
                    raise RuntimeError(f"stale structural receipt {entry['part_id']}")
                row.update(receipt["result"])
                continue
            if args.inventory_only:
                continue
            futures[pool.submit(convert_bounded, args, entry, False, scan=True)] = (row, receipt_path)
        completed = 0
        for future in as_completed(futures):
            row, receipt_path = futures[future]
            outcome = future.result()
            result = ({"status": "structure_proved", "reason": "exact_shell_and_positive_primitive_structure_proved", "structure": outcome["structure"]}
                      if outcome["ok"] else {"status": "structure_rejected", "reason": outcome["error"]})
            atomic_json(receipt_path, {"fingerprint": fingerprint, "closure_sha256": row["closure_sha256"],
                                       "result": result, "worker": outcome.get("worker")})
            row.update(result)
            completed += 1
            if completed % 50 == 0:
                publish("bounded_structural_proofs_in_progress")
    for path, node in index.nodes.items():
        if digest(args.catalog.parent/path) != node["sha256"]:
            raise RuntimeError(f"source dependency changed during scan: {path}")
    config = json.loads((args.output/"configuration.json").read_text())
    if digest(args.catalog) != config["source_catalog_sha256"]:
        raise RuntimeError("canonical manifest changed during structural scan")
    publish("complete" if not any(r["status"] == "pending" for r in rows) else "all_closures_inventoried_proofs_pending")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--solid-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New staged release directory, not canonical")
    p.add_argument("--part", action="append", default=[])
    p.add_argument("--limit", type=int, default=6, help="Maximum end-to-end conversions, one at a time; structural scan covers all closures")
    p.add_argument("--maximum-samples", type=int, default=43)
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--rust-check", action="store_true", help="Pinned generic loader required; only geometry-pass parts")
    p.add_argument("--reconstruct", action="store_true", help="Enable bounded reconstruction for remaining canonical XMLs")
    p.add_argument("--source-primitive-material", action="store_true",
                   help="Opt in to pinned shell material references and guarded direct source-only recipes")
    p.add_argument("--structural-family", action="store_true",
                   help="Explicitly prove source-only rectangular hollow shell + pinned positive stud/tube family; no root whitelist")
    p.add_argument("--hollow-shell-family", action="store_true",
                   help="Separate opt-in: permit zero studs/tubes only after the same exact hollow-shell proof")
    p.add_argument("--stepped-shell-family", action="store_true",
                   help="Separate opt-in: exact two-layer rectangular groove proof; no filled-in grooves")
    p.add_argument("--underside-pin-family", action="store_true",
                   help="Separate opt-in: hash-pinned positive solid stud3 pins at actual cavity-ceiling attachments")
    p.add_argument("--cut-ceiling-family", action="store_true",
                   help="Separate opt-in: actual inverted box4 open cavity walls with exact source-covered material attachment cuts")
    p.add_argument("--top-hollow-stud-family", action="store_true",
                   help="Separate opt-in: actual positive stud2 hollow top studs with a source-covered solid roof/bore floor")
    p.add_argument("--protruding-tube-family", action="store_true",
                   help="Separate opt-in: actual stud4 hollow underside tubes extending below the shell, never clamped to its base")
    p.add_argument("--hollow-prism-family", action="store_true",
                   help="Separate exact source-proof path: hollow slope prism + piecewise-roof clipped support; no XML borrowing")
    p.add_argument("--scan-structural-families", action="store_true",
                   help="Inventory all source-only closures and prove restricted family structure; no geometry/Rust admission")
    p.add_argument("--scan-workers", type=int, default=2, help="Independent bounded CPU proof processes (1..4)")
    p.add_argument("--slice-m", type=float, default=.00005)
    p.add_argument("--timeout-s", type=float, default=120.)
    p.add_argument("--memory-mb", type=int, default=2048)
    args = p.parse_args(argv)
    if args.limit < 0 or args.maximum_samples < 3 or args.timeout_s <= 0 or args.memory_mb < 512:
        p.error("require limit >= 0, samples >= 3, timeout > 0, memory >= 512 MiB")
    if not 1 <= args.scan_workers <= 4:
        p.error("require scan-workers in 1..4")
    if args.hollow_shell_family and not args.structural_family:
        p.error("--hollow-shell-family requires --structural-family")
    if args.stepped_shell_family and not (args.structural_family and args.hollow_shell_family):
        p.error("--stepped-shell-family requires --structural-family --hollow-shell-family")
    if args.underside_pin_family and not (args.structural_family and args.hollow_shell_family):
        p.error("--underside-pin-family requires --structural-family --hollow-shell-family")
    if args.cut_ceiling_family and not (args.structural_family and args.hollow_shell_family):
        p.error("--cut-ceiling-family requires --structural-family --hollow-shell-family")
    if args.top_hollow_stud_family and not (args.structural_family and args.hollow_shell_family):
        p.error("--top-hollow-stud-family requires --structural-family --hollow-shell-family")
    if args.protruding_tube_family and not (args.structural_family and args.hollow_shell_family):
        p.error("--protruding-tube-family requires --structural-family --hollow-shell-family")
    if args.hollow_prism_family and args.scan_structural_families:
        p.error("hollow-prism checkpoint uses explicit bounded parts; no unqualified full scan")
    if args.scan_structural_families and (not args.structural_family or args.part or args.rust_check or args.preview):
        p.error("structural scan requires --structural-family and no --part/--rust-check/--preview")
    if args.output.resolve().is_relative_to(args.catalog.parent.resolve()):
        p.error("output must be outside canonical catalog")
    from so101 import rust_catalog
    from so101.lego_parts_catalog import catalog_read_lock
    config = {"converter_sha256": digest(rust_catalog.__file__), "driver_sha256": digest(__file__),
        "worker_transport": "subprocess_exec",
        "source_catalog_sha256": digest(args.catalog),
        "solid_catalog_sha256": digest(args.solid_root / "catalog.json"),
        "maximum_samples": args.maximum_samples, "reconstruct": args.reconstruct,
        "source_primitive_material": args.source_primitive_material,
        "structural_family": args.structural_family, "hollow_shell_family": args.hollow_shell_family,
        "stepped_shell_family": args.stepped_shell_family, "underside_pin_family": args.underside_pin_family,
        "cut_ceiling_family": args.cut_ceiling_family, "top_hollow_stud_family": args.top_hollow_stud_family,
        "protruding_tube_family": args.protruding_tube_family,
        "scan_structural_families": args.scan_structural_families,
        "scan_workers": args.scan_workers,
        "slice_m": args.slice_m, "timeout_s": args.timeout_s, "memory_mb": args.memory_mb,
        "layered_collision_sha256": digest(Path(rust_catalog.__file__).with_name("layered_collision.py")),
        "dependencies": {key: importlib.metadata.version(key) for key in ("numpy", "scipy", "shapely", "mujoco")}}
    if args.hollow_prism_family:
        config["hollow_prism_family"] = True
        config["prism_core_sha256"] = digest(Path(rust_catalog.__file__).with_name("rust_catalog_prism.py"))
        config["slope_producer_sha256"] = digest(Path(rust_catalog.__file__).with_name("rust_catalog_slope.py"))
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
        if args.scan_structural_families:
            return scan_structural_families(args, entries, fingerprint, started)
        selected = set(args.part)
        unknown = selected - entries.keys()
        if unknown:
            p.error(f"unknown part IDs: {sorted(unknown)}")
        processed = 0
        for row in coverage["parts"]:
            part_id = row["part_id"]
            row["source_only_eligible"] = bool(not row["canonical_xml"] and (args.structural_family or
                (args.source_primitive_material and part_id in rust_catalog.SOURCE_ONLY_PARTS)))
            if row["source_only_eligible"]:
                row.update({"migration_status": "pending", "reason": "guarded_direct_source_not_attempted"})
            row["source_proof_eligible"] = args.hollow_prism_family
            if row["source_proof_eligible"]:
                row.update({"migration_status": "pending", "reason": "exact_hollow_prism_source_proof_not_attempted"})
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
            if args.inventory_only or not (row["eligible"] or row["reconstruction_eligible"] or row["source_only_eligible"] or row["source_proof_eligible"]) or (selected and part_id not in selected) or processed >= args.limit:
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
            result.update({"coverage": dict(row), "wall_seconds": time.monotonic()-per_part,
                           "worker": outcome.get("worker")})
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
    if len(sys.argv) == 3 and sys.argv[1] == "--_conversion-worker":
        conversion_worker(**json.loads(Path(sys.argv[2]).read_text()))
    else:
        sys.exit(main())
