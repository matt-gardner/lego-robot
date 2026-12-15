"""Bounded cohort selection is explicit; a base relationship is not a pass."""
import hashlib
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
    source = tmp_path/'source'
    source.mkdir()
    catalog = source/'catalog.json'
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


def test_refuse_canonical_output_before_any_selection_file_write(monkeypatch,tmp_path):
    module = load_script(monkeypatch)
    source = tmp_path/'source'
    source.mkdir()
    catalog = source/'catalog.json'
    catalog.write_text(json.dumps({'parts':[]}))
    output = source/'bad-output'
    monkeypatch.setattr('sys.argv',['qualify_rust_slope_cohort.py','--catalog',str(catalog),
        '--solid-root',str(tmp_path/'unused'),'--output',str(output)])
    with pytest.raises(SystemExit) as result:
        module.main()
    assert result.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize('mode',['valid','native_requested','wrong_fingerprint'])
def test_seed_genuine_rejection_is_preserved_and_only_new_root_runs(monkeypatch,tmp_path,mode):
    module = load_script(monkeypatch)
    source = tmp_path/'source'
    source.mkdir()
    catalog = source/'catalog.json'
    catalog.write_text(json.dumps({'parts':[
        {'part_id':'3298','base_part_id':'3298','mjcf':'parts/3298/part.xml'},
        {'part_id':'3298p02','base_part_id':'3298','decoration':'print'},
        {'part_id':'3298p03','base_part_id':'3298','decoration':'print'}]}))
    seed = tmp_path/'prototype'
    (seed/'receipts').mkdir(parents=True)
    (seed/'.migration.lock').touch()
    configuration = {'source_catalog_sha256':module.digest(catalog)}
    if mode == 'native_requested':
        configuration['rust_engine_binary_sha256'] = 'f'*64
    (seed/'configuration.json').write_text(json.dumps(configuration))
    fingerprint = hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    if mode == 'wrong_fingerprint':
        fingerprint = '0'*64
    original = seed/'receipts/3298p02.json'
    original.write_text(json.dumps({'fingerprint':fingerprint,'coverage':{
        'part_id':'3298p02','migration_status':'unsupported','reason':'UnsupportedPart: unexplained source facet plane'}}))
    original_hash = module.digest(original)
    output = tmp_path/'cohort'

    def no_geometry(argv):
        # Test selection/report transport only; no source proof or native pass.
        assert argv[argv.index('--limit')+1] == '1'
        assert argv[argv.index('--part')+1] == '3298p03'
        for name in ('configuration.json','coverage.json'):
            (output/name).write_text('{}')
        (output/'receipts').mkdir()
        (output/'receipts/3298p03.json').write_text(json.dumps({'coverage':{
            'part_id':'3298p03','migration_status':'unsupported','reason':'source rejection control'}}))
        return 0

    monkeypatch.setattr(module,'migrate',no_geometry)
    monkeypatch.setattr('sys.argv',['qualify_rust_slope_cohort.py','--catalog',str(catalog),
        '--solid-root',str(tmp_path/'unused'),'--output',str(output),'--base','3298','--seed-from',str(seed)])
    if mode != 'valid':
        with pytest.raises(AssertionError):
            module.main()
        assert module.digest(original) == original_hash
        assert not output.exists()
        return
    assert module.main() == 0
    report = json.loads((output/'bounded-cohort.json').read_text())
    assert report['schema'] == 'rust-catalog-bounded-slope-cohort-v1'
    assert report['declared_bases'] == ['3298']
    assert report['complete_declared_print_count'] == 2 and report['selected'] == ['3298p03']
    assert report['effective_population_statuses'] == {'unsupported':2}
    assert report['proved_count'] == report['actual_new_rust_passes'] == 0
    assert module.digest(original) == original_hash


def test_explicit3298_population_is_not_the_original85root_cohort(monkeypatch):
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for explicit3298 declared population')
    module = load_script(monkeypatch)
    entries = json.loads((Path(value)/'catalog.json').read_text())['parts']
    population,selected,excluded = module.select_cohort(entries,('3298',))
    assert len(population) == 47 and len(selected) == 42 and len(excluded) == 5
    assert '3298' not in selected and not any(part.startswith('3039') for part in selected)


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
