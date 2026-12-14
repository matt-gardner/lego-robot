"""Bounded cohort selection is explicit; a base relationship is not a pass."""
import importlib.util
import json
import os
from pathlib import Path

import pytest


def load_script(monkeypatch):
    scripts = Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('slope_cohort',scripts/'qualify_rust_slope_cohort.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_select_only_declared_source_prints_and_keep_exclusions(monkeypatch):
    module = load_script(monkeypatch)
    entries = [
        {'part_id':'3039','base_part_id':'3039','mjcf':'parts/3039/part.xml'},
        {'part_id':'3039p01','base_part_id':'3039','decoration':'print'},
        {'part_id':'3039d01','base_part_id':'3039','decoration':'sticker'},
        {'part_id':'3039p02','base_part_id':'3039','decoration':'print','mjcf':'existing.xml'},
        {'part_id':'unrelated','base_part_id':'3001','decoration':'print'}]
    population,selected,excluded = module.select_cohort(entries)
    assert len(population) == 3
    assert selected == ['3039p01']
    assert {e['part_id'] for e in excluded} == {'3039d01','3039p02'}


def test_recovery_never_retries_successes_or_genuine_source_rejections(monkeypatch):
    module = load_script(monkeypatch)
    selected = ['success','source_rejected','plane_rejected','timeout','never_finished']
    receipts = {part:{'coverage':{'reason':reason,'migration_status':status}} for part,status,reason in [
        ('success','geometry_checked','sampled_geometry_only_Rust_validation_pending'),
        ('source_rejected','unsupported','UnsupportedPart: unknown or changed slope source descendant'),
        ('plane_rejected','unsupported','UnsupportedPart: unexplained source facet plane'),
        ('timeout','unsupported','worker process exceeded 120.0s wall budget')]}
    assert module.recovery_selection(selected,receipts) == ['timeout','never_finished']


def test_completed_report_retains_cohort_schema_not_selection_schema(monkeypatch, tmp_path):
    module = load_script(monkeypatch)
    catalog = tmp_path/'catalog.json'
    catalog.write_text(json.dumps({'parts': []}))
    output = tmp_path/'cohort'

    def no_workers(argv):
        # Isolate report construction; no actual geometry, native or scan work.
        for name in ('configuration.json', 'coverage.json'):
            (output/name).write_text('{}')
        return 0

    monkeypatch.setattr(module, 'migrate', no_workers)
    monkeypatch.setattr('sys.argv', ['qualify_rust_slope_cohort.py', '--catalog', str(catalog),
        '--solid-root', str(tmp_path/'unused-solids'), '--output', str(output)])
    assert module.main() == 0
    assert json.loads((output/'selection.json').read_text())['schema'] == 'rust-catalog-bounded-slope-selection-v1'
    assert json.loads((output/'bounded-cohort.json').read_text())['schema'] == 'rust-catalog-bounded-slope-cohort-v1'


def test_original_declared_population_is_not_a_proof(monkeypatch):
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for bounded declared slope population')
    module = load_script(monkeypatch)
    entries = json.loads((Path(value)/'catalog.json').read_text())['parts']
    population,selected,excluded = module.select_cohort(entries)
    assert len(population) == 107 and len(selected) == 85 and len(excluded) == 22
    assert '3039' not in selected and '3040b' not in selected and '3037' not in selected
    assert all(row['reason'] == 'actual_thickness_sticker_or_other_nonprint_not_supported' for row in excluded)
