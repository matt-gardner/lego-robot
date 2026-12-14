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
