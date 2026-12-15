#!/usr/bin/env python3
"""Reconcile typed source cohorts with individual Rust-requested stage receipts.

Requested stages, actual native passes and geometry-only proofs are different
populations. A pre-import geometry failure remains an attempted staged ID.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from so101.rust_catalog import atomic_json, digest, rotation, validate_manifest, within

NATIVE = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'


def load(path):
    return json.loads(Path(path).read_text())


def checked_native_receipt(directory,path):
    receipt = load(path)
    pins = {}
    for key in ('asset','rust_check','preview'):
        if key in receipt:
            file = within(directory,receipt[key])
            assert digest(file) == receipt[key+'_sha256'],file
            pins[str(file)] = receipt[key+'_sha256']
    if receipt['coverage']['migration_status'] != 'staged_checked':
        return receipt,None,pins
    check = load(within(directory,receipt['rust_check']))
    assert check['import_status'] == check['drop_status'] == 'passed'
    assert check['engine_version'] == '0.4.0' and check['engine_binary_sha256'] == NATIVE
    assert check['mass_inertia_import_status'] == 'passed' and check['finite'] and check['settled']
    assert check['part_manifest_sha256'] == receipt['asset_sha256']
    part = load(within(directory,receipt['asset']))
    points = validate_manifest(part)
    identity = receipt['coverage']['part_id']
    assert part['part_id'] == identity
    assert len(check['body_mass_properties']) == 1
    actual = check['body_mass_properties'][0]
    assert actual['name'].startswith(identity+'#')
    expected = part['inertial']
    axes = rotation(expected['principal_axes_wxyz'])
    tensor = axes @ np.diag(expected['diagonal_kg_m2']) @ axes.T
    assert np.isclose(actual['mass_kg'],expected['mass_kg'],rtol=1e-10,atol=0)
    np.testing.assert_allclose(actual['center_of_mass_m'],expected['center_of_mass_m'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(actual['tensor_kg_m2'],tensor,rtol=1e-9,atol=1e-18)
    assert check['initial_xyz_m'][2] == check['tabletop_z_m']-float(points[:,2].min())+check['initial_gap_m']
    assert abs(check['terminal_table_gap_m']) <= 1e-4
    return receipt,part,pins


def validate_source_scope(report,catalog_hash):
    # A mislabeled old selection report is not silently decoded as a cohort.
    # Use the corrected producer's fresh output; historical bytes stay intact.
    assert report['schema'] == 'rust-catalog-bounded-slope-cohort-v1'
    assert report['source_catalog_sha256'] == catalog_hash
    assert report['actual_new_rust_passes'] == 0 and report['physics_checks_requested'] == 0
    assert report['full_catalog_structural_scan'] is False
    selected = report['complete_declared_print_population']
    assert len(set(selected)) == len(selected) == report['complete_declared_print_count']
    assert report['population'] == len(selected)+len(report['excluded'])
    assert set(report['receipt_pins']) == set(selected)
    assert sum(report['effective_population_statuses'].values()) == len(selected)
    return set(selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--evidence-root',type=Path,required=True)
    p.add_argument('--source-cohort',action='append',type=Path,required=True,
        help='One correctly typed complete report per disjoint source population; may repeat')
    p.add_argument('--runtime-cohort',action='append',type=Path,required=True,
        help='Rust-requested staged cohort, including its genuine pre-import/native failures')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    root = args.evidence_root
    prior = load(root/'protruding-tube-final-evidence-audit.json')
    catalog = load(args.catalog)
    catalog_hash = digest(args.catalog)
    entries = {entry['part_id']:entry for entry in catalog['parts']}
    source_only = {part for part,entry in entries.items() if not entry.get('mjcf')}
    assert len(entries) == 24985 and len(source_only) == 19447
    old_scan = load(root/'protruding-tube-scan-001/structural-scan.json')
    old_proofs = {r['part_id'] for r in old_scan['entries'] if r['status']=='structure_proved'}
    assert len(old_proofs) == 1491
    old_checked,old_attempted,generic_check_receipts = set(),set(),set()
    pins = {}
    for cohort in prior['runtime_cohorts']:
        directory = Path(cohort['path'])
        assert load(directory/'configuration.json')['rust_engine_binary_sha256'] == NATIVE
        assert digest(directory/'coverage.json') == cohort['coverage_sha256']
        for path in (directory/'receipts').glob('*.json'):
            receipt,part,artifacts = checked_native_receipt(directory,path)
            pins.update(artifacts)
            identity = receipt['coverage']['part_id']
            if identity in source_only:
                old_attempted.add(identity)
                if 'rust_check' in receipt:
                    generic_check_receipts.add(identity)
                if part is not None:
                    old_checked.add(identity)
    assert old_checked == set(prior['source_only_checked_ids']) and len(old_checked) == 69
    assert old_attempted == set(prior['source_only_attempted_ids']) and len(old_attempted) == 75
    proof_assets,report_pins,all_selected = {},{},set()
    geometry_families = set()
    statuses = Counter()
    for directory in args.source_cohort:
        cohort_path = directory/'bounded-cohort.json'
        report = load(cohort_path)
        selected = validate_source_scope(report,catalog_hash)
        assert not all_selected & selected, 'choose one report per disjoint source population'
        all_selected |= selected
        report_pins[str(cohort_path)] = digest(cohort_path)
        for path,expected in report['preserved_prior_file_sha256'].items():
            assert digest(path) == expected,path
        observed_statuses,passed = Counter(),set()
        for identity,record in report['receipt_pins'].items():
            assert digest(record['path']) == record['sha256']
            receipt = load(record['path'])
            assert receipt['coverage']['part_id'] == identity
            observed_statuses[receipt['coverage']['migration_status']] += 1
            if receipt['coverage']['migration_status'] == 'geometry_checked':
                passed.add(identity)
        assert dict(observed_statuses) == report['effective_population_statuses']
        statuses.update(observed_statuses)
        rows = report['proved_source_and_sampled_geometry']
        assert {row['part_id'] for row in rows} == passed and len(rows) == report['proved_count']
        for record in rows:
            identity = record['part_id']
            receipt_path = Path(report['receipt_pins'][identity]['path'])
            receipt = load(receipt_path)
            asset = within(receipt_path.parent.parent,receipt['asset'])
            assert digest(asset) == record['asset_sha256'] == receipt['asset_sha256']
            part = load(asset)
            assert identity == part['part_id'] and identity in source_only
            assert identity not in proof_assets
            assert part['provenance']['source'] == entries[identity]['source']
            for key in ('source_face_coverage','independent_source_boundary_closure','material_probes'):
                assert part['validation'][key]['status'] == 'passed'
            assert part['validation']['geometry']['status'] == 'passed_sampled'
            validate_manifest(part)
            for node in part['provenance']['dependencies']:
                assert digest(within(args.catalog.parent,node['path'])) == node['sha256']
            key = hashlib.sha256(json.dumps(part['shapes'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
            assert key == record['physical_geometry_key_unrounded_si']
            geometry_families.add(key)
            proof_assets[identity] = part
    new_proofs = set(proof_assets)
    assert not old_proofs & new_proofs
    source_checked,source_attempted,base_checked,requested = set(),set(),set(),set()
    actual_rows,failed_rows = [],[]
    fields = ('shapes','inertial','appearance','material','frame','units')
    for directory in args.runtime_cohort:
        assert load(directory/'configuration.json')['rust_engine_binary_sha256'] == NATIVE
        for path in sorted((directory/'receipts').glob('*.json')):
            receipt,part,artifacts = checked_native_receipt(directory,path)
            pins.update(artifacts)
            identity = receipt['coverage']['part_id']
            requested.add(identity)
            if identity in source_only:
                source_attempted.add(identity)
                if 'rust_check' in receipt:
                    generic_check_receipts.add(identity)
            row = {'part_id':identity,'source_only':identity in source_only,'receipt':str(path),
                'receipt_sha256':digest(path),'migration_status':receipt['coverage']['migration_status']}
            if part is None:
                failed_rows.append({**row,'reason':receipt['coverage']['reason'],
                    'generic_rust_check_receipt_present':'rust_check' in receipt})
                continue
            assert part['provenance']['source'] == entries[identity]['source']
            for key in ('source_face_coverage','independent_source_boundary_closure','material_probes'):
                assert part['validation'][key]['status'] == 'passed'
            assert part['validation']['geometry']['status'] == 'passed_sampled'
            for node in part['provenance']['dependencies']:
                assert digest(within(args.catalog.parent,node['path'])) == node['sha256']
            assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
            if identity in source_only:
                source_checked.add(identity)
                assert identity in proof_assets
                assert all(part[field] == proof_assets[identity][field] for field in fields)
            else:
                base_checked.add(identity)
            check = load(within(directory,receipt['rust_check']))
            actual_rows.append({**row,'cells':len(part['shapes']),
                'part_sha256':receipt['asset_sha256'],'native_sha256':NATIVE,
                'source':part['provenance']['source'],'terminal_table_gap_m':check['terminal_table_gap_m'],
                'peak_solver_penetration_m':check['peak_solver_penetration_m']})
    checked = old_checked|source_checked
    attempted = old_attempted|source_attempted
    proofs = old_proofs|new_proofs
    assert checked <= proofs
    result = {'schema':'rust-catalog-slope-proofs-and-actual-native-union-v2',
        'source_catalog_sha256':catalog_hash,'source_cohort_report_sha256':report_pins,
        'audit_validator_sha256':digest(__file__),'source_only_population':len(source_only),'total_catalog_population':len(entries),
        'original_proof_count':len(old_proofs),'original_geometry_families':64,
        'new_slope_source_proofs':len(new_proofs),'new_slope_source_geometry_families':len(geometry_families),
        'total_source_proof_members':len(proofs),'checked_source_only_ids':sorted(checked),
        'attempted_source_only_ids':sorted(attempted),'checked_source_only_count':len(checked),
        'attempted_source_only_count':len(attempted),'proved_but_individually_runtime_untested':len(proofs-checked),
        'generic_rust_check_receipt_present_source_only_ids':sorted(generic_check_receipts),
        'new_individually_runtime_untested_source_proofs':sorted(new_proofs-checked),
        'actual_new_base_bodies':sorted(base_checked),'actual_new_source_only_native_roots':sorted(source_checked-old_checked),
        'actual_new_native_receipts':actual_rows,'actual_new_native_unique_ids':len(base_checked|source_checked),
        'new_rust_requested_unique_ids':sorted(requested),'new_requested_but_not_checked_receipts':failed_rows,
        'new_source_proof_ids':sorted(new_proofs),'source_cohort_effective_statuses':dict(statuses),
        'old_native_cohorts_individually_reconciled':len(prior['runtime_cohorts']),
        'runtime_asset_hashes_verified':pins,'old_failed_quarantines_receipts_and_workers_rewritten':False,
        'canonical_pointer_changed':False,'adopted_as_runtime_defaults':False,
        'limitations':['Rust-requested IDs include genuine pre-import geometry failures, not just native calls',
            'Source proofs and actual per-root runtime checks are separate','Aliases never inherit runtime certification',
            'Nominal ABS/friction are unmeasured','Only original04 upright tabletop checks; no force/grasp/clutch/hardware/general admission']}
    atomic_json(args.output,result)
    print(json.dumps({key:result[key] for key in ('total_source_proof_members','new_slope_source_proofs',
        'checked_source_only_count','attempted_source_only_count','proved_but_individually_runtime_untested',
        'actual_new_base_bodies','actual_new_source_only_native_roots')}))


if __name__ == '__main__':
    main()
