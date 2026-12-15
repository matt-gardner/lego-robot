#!/usr/bin/env python3
"""Allocation244: audit ONLY3684c SOURCE/CAD/mass evidence. NEVER native/preview."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from so101.rust_catalog import atomic_json, digest, validate_manifest
from so101 import rust_catalog_slope as slope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--geometry-stage',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = args.catalog.parent
    if args.output.exists() or args.output.resolve().is_relative_to(root.resolve()):
        parser.error('new immutable output outside canonical catalog required')
    assert not any(k == 'legophys' or k.startswith('legophys.') for k in sys.modules)
    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(repository/'tests'))
    # Independently hand-constructed CAD/control providers are explicitly pinned
    # below. No source/candidate decoder constructs their expected geometry.
    from test_rust_catalog_slope_hollow_stud import independent_CAD
    from test_rust_catalog_slope import signed_moments
    from test_rust_catalog_slope_solid_stud import (analytic_added_stud_cores,physical_tensor,
        test_original_solid_body_own_source_independent_CAD_volume_mass_COM_fulltensor_and_bounds,
        test_original_shape_difference_exactly_two_stud_cores_and_no_removed_material,
        test_changed_mass_COM_and_FULL_tensor_equal_independent_analytic_addition)
    catalog_hash = digest(args.catalog)
    entries = {e['part_id']:e for e in json.loads(args.catalog.read_text())['parts']}
    fixture = root,entries['3684c'],entries
    proof = slope.prove_slope_source(root,entries['3684c'])
    hollow = slope.prove_slope_source(root,entries['3684a'])
    test_original_solid_body_own_source_independent_CAD_volume_mass_COM_fulltensor_and_bounds(proof)
    test_original_shape_difference_exactly_two_stud_cores_and_no_removed_material(fixture,proof)
    test_changed_mass_COM_and_FULL_tensor_equal_independent_analytic_addition(fixture,proof)
    cad_volume,cad_com,cad_tensor = signed_moments(independent_CAD(stud_bore=0))
    delta_volume,delta_mass,delta_com,delta_tensor = analytic_added_stud_cores()
    stage = args.geometry_stage
    with (stage/'.migration.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        receipt_path = stage/'receipts/3684c.json'
        receipt = json.loads(receipt_path.read_text())
        config_path = stage/'configuration.json'
        config = json.loads(config_path.read_text())
        assert config['maximum_samples'] == 43 and config['timeout_s'] == 120 and config['memory_mb'] == 2048
        assert 'rust_engine_binary_sha256' not in config
        assert 'rust_check' not in receipt and 'preview' not in receipt
        assert receipt['coverage']['migration_status'] == 'geometry_checked'
        assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
        asset = stage/receipt['asset']
        assert digest(asset) == receipt['asset_sha256']
        part = json.loads(asset.read_text())
        validate_manifest(part)
        assert part['part_id'] == '3684c'
        assert part['shapes'] == proof['shapes'] and part['inertial'] == proof['inertial']
        assert part['validation']['rust_dynamics']['status'] == 'not_run'
        assert part['validation']['source_geometric_contract']['stud_bore_termination'] == 'NO_BORE_solid_studs'
        assert not (asset.parent/'rust-check.json').exists() and not (asset.parent/'preview.png').exists()
        pins = {str(path):digest(path) for path in (receipt_path,config_path,asset,stage/'coverage.json')}
    assert digest(args.catalog) == catalog_hash
    assert not any(k == 'legophys' or k.startswith('legophys.') for k in sys.modules)
    code = ['src/so101/rust_catalog_slope.py','src/so101/rust_catalog_prism.py',
            'tests/test_rust_catalog_slope_hollow_stud.py','tests/test_rust_catalog_slope_solid_stud.py',
            'scripts/audit_rust_solid_stud_source_cad.py']
    result = {
        'schema':'rust-catalog-actual-solid-stud-source-cad-audit-v1',
        'allocation':'244 ONLYactual3684c SOURCE/CAD-only',
        'scope':'Helper source/CAD evidence only, NOT parent reproduction/publication/native admission',
        'checkout_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repository,text=True).strip(),
        'code_sha256':{path:digest(repository/path) for path in code},
        'source_catalog_sha256':catalog_hash,'source_graph':proof['source_graph'],
        'actual_part_id':'3684c','cells':len(proof['cells']),
        'original_triangles':len(proof['source_triangles_ldu']),'bounds_m':proof['bounds_m'],
        'source_face_coverage':proof['coverage'],'original_source_closure':proof['closure'],
        'source_signed_moments':proof['source_moments'],'candidate_inertial':proof['inertial'],
        'candidate_FULL_tensor_kg_m2':physical_tensor(proof).tolist(),
        'independent_complete_CAD':{'volume_m3':cad_volume,'mass_kg':1050*cad_volume,
            'center_of_mass_m':cad_com.tolist(),'FULL_tensor_kg_m2':cad_tensor.tolist(),
            'construction':'Direct literal body/void/support lofts plus SOLID6-radius studs; no borrowed3684a manifest/mass'},
        'changed_shape_vs_actual3684a':{'body_and_tube_exact_cells_identical':True,
            'no_hollow_body_material_removed':True,'exact_difference':'ONLY two literal faceted radius4 columns atX+-10,Y[-4,0]',
            'added_volume_ldu3_exact':str(delta_volume),'added_mass_kg_analytic':delta_mass,
            'added_COM_m_analytic':delta_com.tolist(),'added_FULL_tensor_kg_m2_analytic':delta_tensor.tolist(),
            'actual_added_mass_kg':proof['inertial']['mass_kg']-hollow['inertial']['mass_kg'],
            'actual3684a_mass_kg':hollow['inertial']['mass_kg'],
            'actual3684a_COM_m':hollow['inertial']['center_of_mass_m'],
            'actual3684a_FULL_tensor_kg_m2':physical_tensor(hollow).tolist(),
            'full_parallel_axis_addition_checked':True},
        'material_air_witnesses':slope.labelled_material_probes(proof),
        'production_source_only_stage_sha256':pins,
        'native_execution':'HELD_UNEXECUTED','World_drop_preview_print_alias_requests':0,
        'legophys_imported':False,'canonical_or_runtime_changed':False,'parent_counts_changed':False,
        'material_assumptions':'UNMEASURED uniform ABS1050kg/m3 and friction0.5; no chemical/hardware measurement',
        'limitations':['Source proof is not native qualification','No force/grasp/clutch/hardware/general admission',
            'ONEactual3684c only; no print/alias/later-family runs','Parent chooses any later native slice']}
    atomic_json(args.output,result)
    print(json.dumps({'audit':str(args.output),'sha256':digest(args.output),'part':'3684c',
        'cells':result['cells'],'triangles':result['original_triangles'],'native':'HELD_UNEXECUTED',
        'mass_kg':proof['inertial']['mass_kg'],'added_mass_kg_analytic':delta_mass}))


if __name__ == '__main__':
    main()
