"""One explicitly bounded EXPERIMENTAL pass over prepared curriculum recipes.

This never flips recipe collection_ready or declares a strategy qualified before
measurement. Parent-supplied validated build identity and actual engine/bridge
proof artifacts must be pinned explicitly. No old snapshots are restored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from so101.rust_demonstrations import (canonical, collect_trace_seed, digest, runtime_identity,
                                      summarize_run, write_new, validate_candidate_context)

SCHEMA = "rust-experimental-candidate-run-v1"


def require_hash(path: Path, expected: str) -> None:
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"required artifact hash mismatch: {path}")


def validate_build(build: dict, *, installed: bool) -> None:
    if build.get("package_version") != "0.4.0" or build.get("snapshot_abi_hex") != b"LEGOPHYS\x00\x04".hex():
        raise ValueError("explicit validated 0.4.0 / snapshot04 identity required")
    require_hash(Path(build["wheel_path"]), build["wheel_sha256"])
    with zipfile.ZipFile(build["wheel_path"]) as archive:
        natives = [name for name in archive.namelist() if name.endswith('.so') and '/_native.' in name]
        if len(natives) != 1 or hashlib.sha256(archive.read(natives[0])).hexdigest() != build["native_sha256"]:
            raise ValueError("wheel/native build identity disagreement")
    if installed:
        actual = runtime_identity()
        for field in ("package_version", "native_sha256", "machine"):
            if actual[field] != build.get(field):
                raise ValueError(f"installed experimental runtime mismatch: {field}")


def prepare_run(curriculum: Path, curriculum_sha: str, build: dict, prerequisites: list[dict],
                output: Path, *, max_frames=120, max_wall_s=60.) -> dict:
    """Pin a run, not execute it. Build/receipt hashes are explicit input facts."""
    require_hash(curriculum, curriculum_sha)
    source = json.loads(curriculum.read_text())
    if source.get("physics_rollouts") != 0 or source.get("collection_ready") is not False:
        raise ValueError("expected a preparation-only curriculum, not prequalified episodes")
    if not 0 < max_frames <= 120 or not 0 < max_wall_s <= 60:
        raise ValueError("experimental per-recipe budget exceeds 120 frames / 60 wall seconds")
    if len(source["recipes"]) > 4:
        raise ValueError("one candidate pass is bounded to at most four prepared recipes")
    validate_build(build, installed=False)
    if {r.get("scope") for r in prerequisites} != {"engine_validation", "wrist_bridge"}:
        raise ValueError("must explicitly pin validated engine and actual wrist bridge receipts")
    for receipt in prerequisites:
        require_hash(Path(receipt["path"]), receipt["sha256"])
    # Validate all recipe/scene/source hashes before creating output artifacts.
    recipes = []
    for entry in source["recipes"]:
        if not entry.get("path"):
            continue
        path = curriculum.parent/entry["path"]
        require_hash(path, entry["sha256"])
        recipe = json.loads(path.read_text())
        require_hash(Path(recipe["scene"]["path"]), recipe["scene"]["sha256"])
        if not recipe["fk_preflight"]["passed"] or not recipe["collection_gate"]["blocked"] or recipe["collection_ready"]:
            raise ValueError("candidate requires passed geometric preflight and unchanged blocked production state")
        for asset in recipe["assets"]:
            for field in ("part_manifest", "rust_check", "receipt"):
                require_hash(Path(asset[field]), asset[field+"_sha256"])
        recipes.append((path, recipe))
    if not recipes:
        raise ValueError("no preflight-valid candidate recipes")
    output.mkdir(parents=True, exist_ok=False, mode=0o755)
    trace_dir = output/'inputs'/'traces'; trace_dir.mkdir(parents=True, mode=0o755)
    context = {"mode": "experimental_candidate", "production_ready": False,
        "expected_runtime": build, "prerequisites": prerequisites, "allowed_inputs": {},
        "scope": "one bounded measured candidate experiment, no prequalification or production admission"}
    inputs = []
    import xml.etree.ElementTree as ET
    for path, recipe in recipes:
        identity = hashlib.sha256(canonical({"recipe_sha256": digest(path), "runtime": build["native_sha256"]}).encode()).hexdigest()[:24]
        xml = Path(recipe['scene']['path'])
        compiler = ET.parse(xml).find('compiler')
        assets = (xml.parent/Path(compiler.get('meshdir', '.'))).resolve()
        rows = [{'phase': phase, 'goal_radians': goal} for phase, goal in
                zip(recipe['script']['phases'], recipe['script']['joint_targets_rad'], strict=True)]
        rows[0]['pre_qpos'] = recipe['initial_qpos']
        trace = {'kind': 'experimental-curriculum-command-seed-v1', 'fps': recipe['script']['fps'],
            'scene_xml_path': str(xml), 'robot_assets_root': str(assets),
            'parent_task_id': f"{recipe['family_id']}:{recipe['target_instance_id']}:grasp",
            'entry': {'root': str(xml.parent), 'scene_family_id': recipe['family_id'],
                      'files_sha256': {'model.xml': recipe['scene']['sha256']}},
            'rows': rows, 'collection_gate': recipe['collection_gate'],
            'controller_kind': 'experimental_geometry_candidate_new_FK_IK_commands',
            'seed_scope': 'fresh prepared scene and commands, not old trajectories or snapshots',
            'task_generation': {'producer': 'experimental-curriculum-v1', 'recipe_path': str(path),
                'recipe_sha256': digest(path), 'family_id': recipe['family_id'], 'stage': recipe['stage'],
                'independent_seed': recipe['lineage']['independent_seed'], 'strategy': recipe['strategy'],
                'catalog_assets': recipe['assets'], 'collection_ready': False}}
        trace_path = trace_dir/f'{identity}.json'; write_new(trace_path, trace)
        context['allowed_inputs'][str(trace_path.resolve())] = digest(trace_path)
        inputs.append({'trace_path': str(trace_path.resolve()), 'trace_sha256': digest(trace_path),
                       'recipe_path': str(path), 'recipe_sha256': digest(path), 'family_id': recipe['family_id']})
    run = {'schema': SCHEMA, 'mode': 'experimental_candidate', 'production_ready': False,
        'physical_qualification': 'not_run', 'admitted': False,
        'curriculum': {'path': str(curriculum.resolve()), 'sha256': curriculum_sha},
        'build': build, 'prerequisites': prerequisites, 'candidate_context': context, 'inputs': inputs,
        'limits': {'max_recipes': 4, 'max_frames_per_recipe': max_frames, 'max_wall_s_per_recipe': max_wall_s,
                   'settle_max_sim_s': 10., 'settle_window_s': 1.},
        'producer_sha256': digest(Path(__file__)),
        'preservation': 'all failures, preflight rejections, original recipes and old runtime datasets retained'}
    write_new(output/'experimental_run.json', run)
    return run


def execute_run(path: Path, expected_run_sha: str) -> dict:
    require_hash(path, expected_run_sha)
    run = json.loads(path.read_text())
    if run['schema'] != SCHEMA or run['mode'] != 'experimental_candidate' or run['production_ready']:
        raise ValueError('not an explicit experimental candidate run')
    validate_build(run['build'], installed=True)
    require_hash(Path(run['curriculum']['path']), run['curriculum']['sha256'])
    limits = run['limits']
    if (len(run['inputs']) > 4 or not 0 < limits['max_frames_per_recipe'] <= 120 or
            not 0 < limits['max_wall_s_per_recipe'] <= 60 or limits['settle_max_sim_s'] > 10 or
            limits['settle_window_s'] != 1.):
        raise ValueError('experimental run exceeds bounded limits')
    for item in run['inputs']:
        require_hash(Path(item['trace_path']), item['trace_sha256'])
        require_hash(Path(item['recipe_path']), item['recipe_sha256'])
        validate_candidate_context(run['candidate_context'], Path(item['trace_path']))
    for item in run['inputs']:
        trace = Path(item['trace_path']); require_hash(trace, item['trace_sha256'])
        require_hash(Path(item['recipe_path']), item['recipe_sha256'])
        validate_candidate_context(run['candidate_context'], trace)
        collect_trace_seed(trace, path.parent, max_frames=limits['max_frames_per_recipe'],
            max_wall_s=limits['max_wall_s_per_recipe'], settle_max_s=limits['settle_max_sim_s'],
            settle_window_s=limits['settle_window_s'], candidate_context=run['candidate_context'])
    return summarize_run(path.parent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    prepare = sub.add_parser('prepare')
    for key in ('curriculum', 'build-identity', 'prerequisites', 'output'):
        prepare.add_argument('--'+key, type=Path, required=True)
    prepare.add_argument('--expected-curriculum-sha256', required=True)
    run = sub.add_parser('run')
    run.add_argument('--manifest', type=Path, required=True)
    run.add_argument('--expected-run-sha256', required=True)
    args = parser.parse_args(argv)
    if args.operation == 'prepare':
        result = prepare_run(args.curriculum, args.expected_curriculum_sha256,
            json.loads(args.build_identity.read_text()), json.loads(args.prerequisites.read_text()), args.output)
        print(json.dumps({'manifest': str(args.output/'experimental_run.json'),
                          'sha256': digest(args.output/'experimental_run.json'), 'recipes': len(result['inputs'])}, indent=2))
    else:
        print(json.dumps(execute_run(args.manifest, args.expected_run_sha256), indent=2))


if __name__ == '__main__':
    main()
