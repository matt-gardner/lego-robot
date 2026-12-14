#!/usr/bin/env python3
"""Reconcile old/new source proofs with INDIVIDUAL native receipts, never aliases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from so101.rust_catalog import atomic_json, digest, validate_manifest

NATIVE = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'


def load(path):
    return json.loads(Path(path).read_text())


def checked_native_receipt(directory,path):
    receipt = load(path)
    pins = {}
    for key in ('asset','rust_check','preview'):
        if key in receipt:
            file = directory/receipt[key]
            assert digest(file) == receipt[key+'_sha256'],file
            pins[str(file)] = receipt[key+'_sha256']
    if receipt['coverage']['migration_status'] != 'staged_checked':
        return receipt,None,pins
    check = load(directory/receipt['rust_check'])
    assert check['import_status'] == check['drop_status'] == 'passed'
    assert check['engine_version'] == '0.4.0' and check['engine_binary_sha256'] == NATIVE
    assert check['mass_inertia_import_status'] == 'passed' and check['finite'] and check['settled']
    assert check['part_manifest_sha256'] == receipt['asset_sha256']
    part = load(directory/receipt['asset'])
    validate_manifest(part)
    assert part['part_id'] == receipt['coverage']['part_id']
    return receipt,part,pins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--evidence-root',type=Path,required=True)
    p.add_argument('--source-cohort',type=Path,required=True)
    p.add_argument('--runtime-cohort',action='append',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    root = args.evidence_root
    prior = load(root/'protruding-tube-final-evidence-audit.json')
    catalog = load(args.catalog)
    entries = {entry['part_id']:entry for entry in catalog['parts']}
    source_only = {part for part,entry in entries.items() if not entry.get('mjcf')}
    assert len(entries) == 24985 and len(source_only) == 19447
    old_scan = load(root/'protruding-tube-scan-001/structural-scan.json')
    old_proofs = {r['part_id'] for r in old_scan['entries'] if r['status']=='structure_proved'}
    assert len(old_proofs) == 1491
    old_checked,old_attempted = set(),set()
    pins = {}
    for cohort in prior['runtime_cohorts']:
        directory = Path(cohort['path'])
        assert digest(directory/'coverage.json') == cohort['coverage_sha256']
        for path in (directory/'receipts').glob('*.json'):
            receipt,part,artifacts = checked_native_receipt(directory,path)
            pins.update(artifacts)
            identity = receipt['coverage']['part_id']
            if identity in source_only:
                old_attempted.add(identity)
                if part is not None:
                    old_checked.add(identity)
    assert old_checked == set(prior['source_only_checked_ids']) and len(old_checked) == 69
    assert old_attempted == set(prior['source_only_attempted_ids']) and len(old_attempted) == 75
    cohort_path = args.source_cohort/'bounded-cohort.json'
    source_report = load(cohort_path)
    assert source_report['source_catalog_sha256'] == digest(args.catalog)
    assert source_report['complete_declared_print_count'] == 85 and source_report['population'] == 107
    assert len(source_report['excluded']) == 22
    assert source_report['actual_new_rust_passes'] == 0
    for path,expected in source_report['preserved_prior_file_sha256'].items():
        assert digest(path) == expected,path
    for record in source_report['receipt_pins'].values():
        assert digest(record['path']) == record['sha256']
    proof_assets = {}
    for record in source_report['proved_source_and_sampled_geometry']:
        identity = record['part_id']
        receipt_path = Path(source_report['receipt_pins'][identity]['path'])
        receipt = load(receipt_path)
        asset = receipt_path.parent.parent/receipt['asset']
        assert digest(asset) == record['asset_sha256'] == receipt['asset_sha256']
        part = load(asset)
        assert identity == part['part_id'] and identity in source_only
        assert part['provenance']['source'] == entries[identity]['source']
        assert part['validation']['source_face_coverage']['status'] == 'passed'
        assert part['validation']['independent_source_boundary_closure']['status'] == 'passed'
        assert part['validation']['geometry']['status'] == 'passed_sampled'
        assert part['validation']['material_probes']['status'] == 'passed'
        validate_manifest(part)
        for node in part['provenance']['dependencies']:
            assert digest(args.catalog.parent/node['path']) == node['sha256']
        proof_assets[identity] = part
    new_proofs = set(proof_assets)
    assert len(new_proofs) == source_report['proved_count']
    assert not old_proofs & new_proofs
    new_checked,new_attempted,base_checked = set(),set(),set()
    actual_rows = []
    fields = ('shapes','inertial','appearance','material','frame','units')
    for directory in args.runtime_cohort:
        for path in sorted((directory/'receipts').glob('*.json')):
            receipt,part,artifacts = checked_native_receipt(directory,path)
            pins.update(artifacts)
            identity = receipt['coverage']['part_id']
            assert part is not None
            assert part['provenance']['source'] == entries[identity]['source']
            for key in ('source_face_coverage','independent_source_boundary_closure','material_probes'):
                assert part['validation'][key]['status'] == 'passed'
            assert part['validation']['geometry']['status'] == 'passed_sampled'
            for node in part['provenance']['dependencies']:
                assert digest(args.catalog.parent/node['path']) == node['sha256']
            assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
            if identity in source_only:
                new_attempted.add(identity)
                new_checked.add(identity)
                assert identity in proof_assets
                assert all(part[field] == proof_assets[identity][field] for field in fields)
            else:
                base_checked.add(identity)
            check = load(directory/receipt['rust_check'])
            actual_rows.append({'part_id':identity,'source_only':identity in source_only,
                'receipt':str(path),'receipt_sha256':digest(path),'cells':len(part['shapes']),
                'part_sha256':receipt['asset_sha256'],'native_sha256':NATIVE,
                'source':part['provenance']['source'],'terminal_table_gap_m':check['terminal_table_gap_m'],
                'peak_solver_penetration_m':check['peak_solver_penetration_m']})
    assert not old_checked & new_checked and not old_attempted & new_attempted
    assert new_checked == {'3037ps4','3039p04'} and len(base_checked) == 5
    checked = old_checked|new_checked
    attempted = old_attempted|new_attempted
    proofs = old_proofs|new_proofs
    assert checked <= proofs
    statuses = source_report['effective_population_statuses']
    assert sum(statuses.values()) == 85
    result = {'schema':'rust-catalog-slope-proofs-and-actual-native-union-v1',
        'source_catalog_sha256':digest(args.catalog),'source_cohort_report_sha256':digest(cohort_path),
        'audit_validator_sha256':digest(__file__),'source_only_population':len(source_only),'total_catalog_population':len(entries),
        'original_proof_count':len(old_proofs),'original_geometry_families':64,
        'new_slope_source_proofs':len(new_proofs),'new_slope_source_geometry_families':source_report['unique_geometry_families'],
        'total_source_proof_members':len(proofs),'checked_source_only_ids':sorted(checked),
        'attempted_source_only_ids':sorted(attempted),'checked_source_only_count':len(checked),
        'attempted_source_only_count':len(attempted),'proved_but_individually_runtime_untested':len(proofs-checked),
        'new_individually_runtime_untested_source_proofs':sorted(new_proofs-new_checked),
        'actual_new_base_bodies':sorted(base_checked),'actual_new_source_only_native_roots':sorted(new_checked),
        'actual_new_native_receipts':actual_rows,'actual_new_native_unique_ids':len(base_checked|new_checked),
        'new_source_proof_ids':sorted(new_proofs),'source_cohort_effective_statuses':statuses,
        'old_native_cohorts_individually_reconciled':len(prior['runtime_cohorts']),
        'runtime_asset_hashes_verified':pins,'old_failed_quarantines_receipts_and_workers_rewritten':False,
        'canonical_pointer_changed':False,'adopted_as_runtime_defaults':False,
        'limitations':['Source proofs and actual per-root runtime checks are separate',
            'Five actual canonical-XML body entries used source-only geometry, not their XML',
            'Prints never inherit runtime certification','Nominal ABS/friction are unmeasured',
            'Only original04 upright tabletop checks; no force/grasp/clutch/hardware/general admission']}
    atomic_json(args.output,result)
    print(json.dumps({key:result[key] for key in ('total_source_proof_members','new_slope_source_proofs',
        'checked_source_only_count','attempted_source_only_count','proved_but_individually_runtime_untested',
        'actual_new_base_bodies','actual_new_source_only_native_roots')}))


if __name__ == '__main__':
    main()
