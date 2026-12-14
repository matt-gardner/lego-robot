#!/usr/bin/env python3
"""Bounded declared-base slope print cohort, not a full catalog proof scan.

Every selected root gets its own bounded exact source/geometry proof. No
runtime pass or mass/appearance is inherited from the declared base relation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from so101.rust_catalog import atomic_json, digest
from migrate_rust_catalog import main as migrate

BASES = ('3040b','3039','3037')


def select_cohort(entries):
    population = [e for e in entries if e.get('base_part_id') in BASES and e['part_id'] not in BASES]
    selected,excluded = [],[]
    for entry in population:
        if entry.get('mjcf'):
            excluded.append({'part_id':entry['part_id'],'reason':'not_source_only'})
        elif entry.get('decoration') != 'print':
            excluded.append({'part_id':entry['part_id'],'reason':'actual_thickness_sticker_or_other_nonprint_not_supported'})
        else:
            selected.append(entry['part_id'])
    return population,sorted(selected),excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--solid-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    catalog_hash = digest(args.catalog)
    entries = json.loads(args.catalog.read_text())['parts']
    population,selected,excluded = select_cohort(entries)
    selection = {'schema':'rust-catalog-bounded-slope-selection-v1','source_catalog_sha256':catalog_hash,
        'declared_bases':BASES,'population':len(population),'selected':selected,'selected_count':len(selected),
        'excluded':excluded,'base_and_decoration_counts':dict(Counter(
            e.get('base_part_id','')+':'+e.get('decoration','') for e in population)),
        'selection_basis':'declared_base_relationship_for_selection_only_never_geometry_or_runtime_inheritance',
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
    receipts = [json.loads((args.output/'receipts'/f'{part}.json').read_text()) for part in selected]
    statuses = Counter(r['coverage']['migration_status'] for r in receipts)
    proved = []
    for receipt in receipts:
        if receipt['coverage']['migration_status'] != 'geometry_checked':
            continue
        assert receipt['worker']['exitcode'] == 0 and receipt['worker']['response_written'] is True
        asset = args.output/receipt['asset']
        assert digest(asset) == receipt['asset_sha256']
        part = json.loads(asset.read_text())
        assert part['validation']['source_face_coverage']['status'] == 'passed'
        assert part['validation']['independent_source_boundary_closure']['status'] == 'passed'
        assert part['validation']['geometry']['status'] == 'passed_sampled'
        assert 'rust_check' not in receipt
        proved.append({'part_id':part['part_id'],'cells':len(part['shapes']),
            'asset_sha256':receipt['asset_sha256'],'source':part['provenance']['source'],
            'runtime_certification':'not_run'})
    report = {'schema':'rust-catalog-bounded-slope-cohort-v1',**selection,'statuses':dict(statuses),
        'proved_source_and_sampled_geometry':proved,'proved_count':len(proved),
        'individually_runtime_untested':len(proved),'actual_new_rust_passes':0,
        'receipt_sha256':{p:digest(args.output/'receipts'/f'{p}.json') for p in selected},
        'configuration_sha256':digest(args.output/'configuration.json'),
        'coverage_sha256':digest(args.output/'coverage.json'),
        'rejection_reasons':dict(Counter(r['coverage']['reason'] for r in receipts
                                      if r['coverage']['migration_status'] != 'geometry_checked')),
        'canonical_pointer_changed':False}
    atomic_json(args.output/'bounded-cohort.json',report)
    print(json.dumps({key:report[key] for key in ('population','selected_count','statuses','proved_count','actual_new_rust_passes')}))
    return result


if __name__ == '__main__':
    raise SystemExit(main())
