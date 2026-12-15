#!/usr/bin/env python3
"""Bounded declared-base slope print cohort, not a full catalog proof scan.

Every selected root gets its own bounded exact source/geometry proof. No
runtime pass or mass/appearance is inherited from the declared base relation.
Recovery uses a NEW immutable output and preserves every prior failure byte.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path

from so101.rust_catalog import atomic_json, digest, validate_manifest
from migrate_rust_catalog import main as migrate

BASES = ('3040b','3039','3037')


def select_cohort(entries,bases=BASES):
    population = [e for e in entries if e.get('base_part_id') in bases and e['part_id'] not in bases]
    selected,excluded = [],[]
    for entry in population:
        if entry.get('mjcf'):
            excluded.append({'part_id':entry['part_id'],'reason':'not_source_only'})
        elif entry.get('decoration') != 'print':
            excluded.append({'part_id':entry['part_id'],'reason':'actual_thickness_sticker_or_other_nonprint_not_supported'})
        else:
            selected.append(entry['part_id'])
    return population,sorted(selected),excluded


def recovery_selection(selected,receipts):
    """Retry only computational budget failures or roots never completed."""
    return [part for part in selected if part not in receipts or
            receipts[part]['coverage']['reason'].startswith('worker process exceeded ')]


def prove_receipt(directory,receipt,*,source_root=None,entry=None):
    if receipt['coverage']['migration_status'] != 'geometry_checked':
        return None
    assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
    asset = directory/receipt['asset']
    assert digest(asset) == receipt['asset_sha256']
    part = json.loads(asset.read_text())
    assert part['part_id'] == receipt['coverage']['part_id']
    validate_manifest(part)
    if entry is not None:
        assert part['provenance']['source'] == entry['source']
    if source_root is not None:
        for dependency in part['provenance']['dependencies']:
            assert digest(source_root/dependency['path']) == dependency['sha256']
    assert part['validation']['source_face_coverage']['status'] == 'passed'
    assert part['validation']['independent_source_boundary_closure']['status'] == 'passed'
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert 'rust_check' not in receipt
    key = hashlib.sha256(json.dumps(part['shapes'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'part_id':part['part_id'],'cells':len(part['shapes']),
        'physical_geometry_key_unrounded_si':key,'asset_sha256':receipt['asset_sha256'],
        'source':part['provenance']['source'],'runtime_certification':'not_run'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--solid-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base',action='append',default=[],
        help='Explicit declared-base selection only, not a geometry/runtime pass; defaults to original three slopes')
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument('--recover-from',type=Path,
        help='Stopped prior cohort: NEW producer/output for only timeout or unattempted roots')
    prior.add_argument('--seed-from',type=Path,
        help='Completed geometry-only prototype receipts; preserve successes/genuine failures, run only unfinished roots')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.catalog.parent.resolve()):
        parser.error('output must be outside canonical catalog before writing cohort metadata')
    catalog_hash = digest(args.catalog)
    entries = json.loads(args.catalog.read_text())['parts']
    entry_by_id = {entry['part_id']:entry for entry in entries}
    bases = tuple(dict.fromkeys(args.base or BASES))
    if args.base and any(base not in entry_by_id for base in bases):
        parser.error('explicit base must exist in the source catalog')
    population,all_selected,excluded = select_cohort(entries,bases)
    selected = all_selected
    previous,snapshot = {},{}
    prior_directory = args.recover_from or args.seed_from
    if prior_directory:
        assert args.output.resolve() != prior_directory.resolve()
        # Read-only lock proves no prior driver is still writing its cohort.
        with (prior_directory/'.migration.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            configuration = json.loads((prior_directory/'configuration.json').read_text())
            assert configuration['source_catalog_sha256'] == catalog_hash
            assert 'rust_engine_binary_sha256' not in configuration, 'source cohort seed must be geometry-only'
            if args.recover_from:
                prior_selection = json.loads((prior_directory/'selection.json').read_text())
                assert prior_selection['source_catalog_sha256'] == catalog_hash
                assert prior_selection['selected'] == all_selected
            else:
                prior_ids = {path.stem for path in (prior_directory/'receipts').glob('*.json')}
                assert prior_ids <= set(all_selected), 'prototype contains roots outside explicit base selection'
            prior_fingerprint = hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
            for part in all_selected:
                path = prior_directory/'receipts'/f'{part}.json'
                if path.is_file():
                    receipt = json.loads(path.read_text())
                    assert receipt['coverage']['part_id'] == part
                    assert receipt['fingerprint'] == prior_fingerprint
                    prove_receipt(prior_directory,receipt,source_root=args.catalog.parent,entry=entry_by_id[part])
                    previous[part] = receipt
            snapshot = {str(path):digest(path) for path in sorted(prior_directory.rglob('*')) if path.is_file()}
            selected = recovery_selection(all_selected,previous)
    selection = {'schema':'rust-catalog-bounded-slope-selection-v1','source_catalog_sha256':catalog_hash,
        'cohort_selector_sha256':digest(__file__),
        'declared_bases':bases,'population':len(population),'selected':selected,'selected_count':len(selected),
        'complete_declared_print_population':all_selected,'complete_declared_print_count':len(all_selected),
        'excluded':excluded,'base_and_decoration_counts':dict(Counter(
            e.get('base_part_id','')+':'+e.get('decoration','') for e in population)),
        'selection_basis':'declared_base_relationship_for_selection_only_never_geometry_or_runtime_inheritance',
        'recovery_from':str(args.recover_from) if args.recover_from else None,
        'seed_from':str(args.seed_from) if args.seed_from else None,
        'prior_receipt_reuse_rule':'retain_verified_geometry_successes_and_genuine_rejections_never_inherit_native_passes',
        'preserved_prior_file_sha256':snapshot,
        'prior_completed_receipts':len(previous),'prior_statuses':dict(Counter(
            r['coverage']['migration_status'] for r in previous.values())),
        'physics_checks_requested':0,'full_catalog_structural_scan':False}
    selection_path = args.output/'selection.json'
    if selection_path.exists():
        assert json.loads(selection_path.read_text()) == json.loads(json.dumps(selection))
    else:
        atomic_json(selection_path,selection)
    assert digest(args.catalog) == catalog_hash
    argv = ['--catalog',str(args.catalog),'--solid-root',str(args.solid_root),'--output',str(args.output),
        '--hollow-prism-family','--limit',str(len(selected))]
    for part in selected:
        argv.extend(['--part',part])
    result = migrate(argv)
    assert digest(args.catalog) == catalog_hash
    for path,expected in snapshot.items():
        assert digest(path) == expected,path
    fresh = {part:json.loads((args.output/'receipts'/f'{part}.json').read_text()) for part in selected}
    receipts = {**previous,**fresh}
    assert set(receipts) == set(all_selected)
    proved = []
    receipt_pins = {}
    for part,receipt in receipts.items():
        directory = args.output if part in fresh else prior_directory
        record = prove_receipt(directory,receipt,source_root=args.catalog.parent,entry=entry_by_id[part])
        if record:
            proved.append(record)
        receipt_pins[part] = {'path':str(directory/'receipts'/f'{part}.json'),
            'sha256':digest(directory/'receipts'/f'{part}.json')}
    families = {}
    for record in proved:
        families.setdefault(record['physical_geometry_key_unrounded_si'],[]).append(record['part_id'])
    report = {**selection,'schema':'rust-catalog-bounded-slope-cohort-v1',
        'new_attempt_statuses':dict(Counter(r['coverage']['migration_status'] for r in fresh.values())),
        'effective_population_statuses':dict(Counter(r['coverage']['migration_status'] for r in receipts.values())),
        'proved_source_and_sampled_geometry':proved,'proved_count':len(proved),
        'new_proved_count':sum(r['coverage']['migration_status']=='geometry_checked' for r in fresh.values()),
        'exact_geometry_families':families,'unique_geometry_families':len(families),
        'individually_runtime_untested_in_this_source_cohort':len(proved),'actual_new_rust_passes':0,
        'receipt_pins':receipt_pins,'configuration_sha256':digest(args.output/'configuration.json'),
        'coverage_sha256':digest(args.output/'coverage.json'),
        'effective_rejection_reasons':dict(Counter(r['coverage']['reason'] for r in receipts.values()
                                      if r['coverage']['migration_status'] != 'geometry_checked')),
        'prior_receipts_and_partial_workers_rewritten':False,'canonical_pointer_changed':False}
    atomic_json(args.output/'bounded-cohort.json',report)
    print(json.dumps({key:report[key] for key in ('population','selected_count','new_attempt_statuses',
        'effective_population_statuses','proved_count','new_proved_count','actual_new_rust_passes')}))
    return result


if __name__ == '__main__':
    raise SystemExit(main())
