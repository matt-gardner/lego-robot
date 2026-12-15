"""Read-only evidence audits bind an actual runtime result to its own part."""
import importlib.util
import json
from pathlib import Path

import pytest

from so101.rust_catalog import digest


def audit_module():
    path = Path(__file__).resolve().parents[1]/'scripts/audit_rust_slope_population.py'
    spec = importlib.util.spec_from_file_location('slope_population_audit',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_genuine_requested_geometry_failure_remains_no_native_pass(tmp_path):
    module = audit_module()
    path = tmp_path/'receipt.json'
    receipt = {'coverage':{'part_id':'3298p02','migration_status':'unsupported',
        'reason':'UnsupportedPart: unexplained source facet plane'}}
    path.write_text(json.dumps(receipt))
    actual,part,pins = module.checked_native_receipt(tmp_path,path)
    assert actual == receipt and part is None and pins == {}


def test_source_scope_requires_correct_producer_schema_not_decoder_exception():
    module = audit_module()
    with pytest.raises(AssertionError):
        module.validate_source_scope({'schema':'rust-catalog-bounded-slope-selection-v1'},'h')
    valid = {'schema':'rust-catalog-bounded-slope-cohort-v1','source_catalog_sha256':'h',
        'actual_new_rust_passes':0,'physics_checks_requested':0,'full_catalog_structural_scan':False,
        'complete_declared_print_population':[],'complete_declared_print_count':0,
        'population':0,'excluded':[],'receipt_pins':{},'effective_population_statuses':{}}
    assert module.validate_source_scope(valid,'h') == set()
    invalid = dict(valid,population=1)
    with pytest.raises(AssertionError):
        module.validate_source_scope(invalid,'h')


@pytest.mark.parametrize('mutation',['borrowed_manifest','different_native'])
def test_runtime_receipt_cannot_be_borrowed_or_silently_change_native(tmp_path,mutation):
    module = audit_module()
    asset = tmp_path/'part.json'
    asset.write_text('{}')
    check = {'import_status':'passed','drop_status':'passed','engine_version':'0.4.0',
        'engine_binary_sha256':module.NATIVE,'mass_inertia_import_status':'passed',
        'finite':True,'settled':True,'part_manifest_sha256':digest(asset)}
    if mutation == 'borrowed_manifest':
        check['part_manifest_sha256'] = '0'*64
    else:
        check['engine_binary_sha256'] = 'f'*64
    native = tmp_path/'rust-check.json'
    native.write_text(json.dumps(check))
    receipt = {'coverage':{'part_id':'test','migration_status':'staged_checked'},
        'asset':asset.name,'asset_sha256':digest(asset),
        'rust_check':native.name,'rust_check_sha256':digest(native)}
    path = tmp_path/'receipt.json'
    path.write_text(json.dumps(receipt))
    with pytest.raises(AssertionError):
        module.checked_native_receipt(tmp_path,path)
