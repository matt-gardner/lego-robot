#!/usr/bin/env python3
"""Verify historical proofs/quarantines/cohorts without modifying or rescanning."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess

from so101 import rust_catalog
from so101.rust_catalog import atomic_json, digest


def functions(text):
    return {node.name:ast.get_source_segment(text,node) for node in ast.parse(text).body
            if isinstance(node,ast.FunctionDef)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-root',type=Path,required=True)
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    root = args.evidence_root
    prior_path = root/'protruding-tube-final-evidence-audit.json'
    prior = json.loads(prior_path.read_text())
    preserved = prior['old_pinned_hashes_verified']
    for path,expected in preserved.items():
        assert digest(path) == expected,path
    scan_path = root/'protruding-tube-scan-001/structural-scan.json'
    assert digest(scan_path) == prior['scan_sha256_after_hash_only_resume']
    scan = json.loads(scan_path.read_text())
    assert scan['entry_status_counts']['structure_proved'] == 1491
    assert scan['unique_physical_geometry_families'] == 64
    assert len(scan['source_dependency_sha256']) == 30105
    for path,expected in scan['source_dependency_sha256'].items():
        assert digest(args.source_root/path) == expected,path
    assert digest(args.source_root/'catalog.json') == scan['source_catalog_sha256']
    workers = []
    for receipt_path in sorted((scan_path.parent/'structural-receipts').glob('*.json')):
        receipt = json.loads(receipt_path.read_text())
        assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
        workers.append(receipt_path)
    assert len(workers) == 2636
    artifacts,cohorts = {},[]
    for cohort in prior['runtime_cohorts']:
        directory = Path(cohort['path'])
        assert digest(directory/'coverage.json') == cohort['coverage_sha256']
        for path in (directory/'receipts').glob('*.json'):
            receipt = json.loads(path.read_text())
            for key in ('asset','rust_check','preview'):
                if key in receipt:
                    asset = directory/receipt[key]
                    assert digest(asset) == receipt[key+'_sha256']
                    artifacts[str(asset)] = receipt[key+'_sha256']
        cohorts.append(cohort)
    assert len(cohorts) == 19
    repository = Path(__file__).resolve().parents[1]
    baseline = subprocess.check_output(['git','show','5fac16e810c83564c6fb5f16f8090e6f26c48e72:src/so101/rust_catalog.py'],
        cwd=repository,text=True)
    old,new = functions(baseline),functions(Path(rust_catalog.__file__).read_text())
    unchanged = sorted(set(old)-{'convert_part'})
    assert set(new) == set(old)
    for name in unchanged:
        assert old[name] == new[name],name
    archive = root/'catalog-stud2a-zero-gain-checkpoint.bundle'
    assert digest(archive) == '13a39fff266130a282ad9bafc9e7a8ae2b1cff8c8af6f1f14d3a8162090c7d05'
    result = {'schema':'rust-catalog-slope-old-evidence-retention-v1',
        'prior_evidence_audit_sha256':digest(prior_path),'prior_scan_sha256':digest(scan_path),
        'source_catalog_sha256':scan['source_catalog_sha256'],'source_dependency_hashes_recomputed':30105,
        'prior_proved_members':1491,'prior_geometry_families':64,'worker_clean_exit_receipts_verified':len(workers),
        'prior_hashes_verified':preserved,'old_runtime_cohorts_verified':len(cohorts),
        'old_recorded_runtime_artifacts_verified':len(artifacts),'runtime_cohorts':cohorts,
        'all_previous_catalog_functions_unchanged_except_opt_in_dispatch':unchanged,
        'archival_zero_gain_stud2a_bundle_sha256':digest(archive),
        'archival_zero_gain_stud2a_checkpoint_sha256':digest(root/'checkpoint-stud2a-zero-gain.json'),
        'quarantines_and_producer_hashes_rewritten':False,'new_structural_scan_performed':False,
        'canonical_pointer_changed':False}
    atomic_json(args.output,result)
    print(json.dumps({key:result[key] for key in ('source_dependency_hashes_recomputed',
        'prior_proved_members','worker_clean_exit_receipts_verified','old_runtime_cohorts_verified',
        'old_recorded_runtime_artifacts_verified')}))


if __name__ == '__main__':
    main()
