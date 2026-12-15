#!/usr/bin/env python3
"""Read-only bounded source/native artifact audit; never re-run dynamics/scan."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from so101.rust_catalog import atomic_json, digest, rotation, validate_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--part',default='3040b')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    root = args.cohort
    receipt_path = root/'receipts'/f'{args.part}.json'
    receipt = json.loads(receipt_path.read_text())
    files = [root/'configuration.json',root/'coverage.json',receipt_path]
    for key in ('asset','rust_check','preview'):
        path = root/receipt[key]
        assert digest(path) == receipt[key+'_sha256']
        files.append(path)
    assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
    part = json.loads((root/receipt['asset']).read_text())
    native = json.loads((root/receipt['rust_check']).read_text())
    assert native['part_manifest_sha256'] == receipt['asset_sha256']
    points = validate_manifest(part)
    validation = part['validation']
    assert validation['geometry']['status'] == 'passed_sampled'
    assert validation['source_face_coverage']['status'] == 'passed'
    assert validation['independent_source_boundary_closure']['status'] == 'passed'
    assert validation['material_probes']['status'] == 'passed'
    assert native['engine_version'] == '0.4.0'
    assert native['engine_binary_sha256'] == 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
    assert native['import_status'] == native['drop_status'] == 'passed'
    assert native['mass_inertia_import_status'] == 'passed'
    assert native['finite'] and native['settled']
    assert abs(native['terminal_table_gap_m']) <= 1e-4
    assert native['initial_xyz_m'][2] == native['tabletop_z_m']-float(points[:,2].min())+native['initial_gap_m']
    source_hashes = {}
    for node in part['provenance']['dependencies']:
        assert digest(args.source/node['path']) == node['sha256']
        source_hashes[node['path']] = node['sha256']
    inertial = part['inertial']
    axes = rotation(inertial['principal_axes_wxyz'])
    tensor = axes @ np.diag(inertial['diagonal_kg_m2']) @ axes.T
    moments = validation['independent_source_mass_COM_full_tensor']
    np.testing.assert_allclose(tensor,moments['tensor_kg_m2'],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(inertial['center_of_mass_m'],moments['center_of_mass_m'],rtol=0,atol=1e-15)
    result = {'schema':'rust-catalog-slope-bounded-audit-v1','cohort':str(root),
        'part_id':args.part,'audit_checkout_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'files_sha256':{str(path):digest(path) for path in files},'source_dependencies_sha256':source_hashes,
        'producer_pins':{k:v for k,v in part['provenance'].items() if k.endswith('_sha256')},
        'body_cells':len(part['shapes']),'bounds_m':[points.min(0).tolist(),points.max(0).tolist()],
        'source_coverage':validation['source_face_coverage'],
        'source_closure':validation['independent_source_boundary_closure'],
        'source_moments':moments,'candidate_inertial':inertial,'candidate_tensor_kg_m2':tensor.tolist(),
        'source_material_air_witnesses':len(validation['material_probes']['probes']),
        'exact_section_samples':{axis:len(report['samples']) for axis,report in validation['geometry']['axes'].items()},
        'retained_float_diagnostic_status':validation['retained_legacy_float_union_diagnostic']['status'],
        'original_native_drop':native,'actual_runtime_parts_checked':[args.part],
        'canonical_pointer_changed':False,'structural_scan_performed':False,
        'limitations':['Actual body only; aliases inherit no runtime pass','Nominal ABS/friction are unmeasured',
            'No force/grasp/clutch/hardware/general admission from upright tabletop drop']}
    atomic_json(args.output,result)
    print(json.dumps({'audit':str(args.output),'audit_sha256':digest(args.output),
        'cells':result['body_cells'],'source_triangles':result['source_coverage']['source_triangles'],
        'native_version':native['engine_version'],'terminal_table_gap_m':native['terminal_table_gap_m']}))


if __name__ == '__main__':
    main()
