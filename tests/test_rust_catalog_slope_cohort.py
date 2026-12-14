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
