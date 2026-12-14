"""Narrow pattern-text exception is not a metal/flexible material policy waiver."""
import json
import os
from pathlib import Path

import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope


def declared_print():
    return {'description':'Slope Brick 33 3 x 2 with Blue and Metallic Gold Mechanical Foot Pattern',
        'decoration':'print','base_part_relationship':{'kind':'pattern_of','geometry_equivalence':'not_qualified'},
        'family':'slope','ldraw_org':['Part UPDATE 2026-07'],'tags':[]}


def test_declared_pattern_appearance_word_is_not_a_physical_material_proof():
    # Not rejected by this metadata guard is NOT source closure, material
    # identification or runtime certification. Those later guards still apply.
    assert slope._assert_nominal_rigid_metadata(declared_print()) is None


@pytest.mark.parametrize('physical',['Metal','Steel','Rubber','Electric','Flexible','Metallic Gold'])
def test_physical_prefix_exclusions_keep_precedence(physical):
    entry = declared_print()
    entry['description'] = physical+' Slope Brick with Blue Metallic Gold Pattern'
    with pytest.raises(rc.UnsupportedPart,match='material'):
        slope._assert_nominal_rigid_metadata(entry)


@pytest.mark.parametrize('override',[
    {'family':'metal'},{'family':'flexible'},{'ldraw_org':['Shortcut UPDATE 2026-07']},
    {'ldraw_org':['FlexiblePart']},{'tags':['metal']},{'tags':['electric']},
    {'material':'steel'},{'materials':['ABS','rubber']},{'material_type':'metal'},
    {'assembly':True},{'is_assembly':True},{'is_assembled':True},{'mixed_material':True},
    {'material':'mixed'},{'tags':['mixed-material']},{'body_material':'steel'},
    {'flexible':True},{'is_rigid':False},{'rigid_material_supported':False}])
def test_structural_fields_material_and_assembly_flags_cannot_be_overridden_by_print_text(override):
    entry = dict(declared_print(),**override)
    with pytest.raises(rc.UnsupportedPart,match='material'):
        slope._assert_nominal_rigid_metadata(entry)


@pytest.mark.parametrize('override',[
    {'decoration':'sticker'},{'decoration':'undecorated'},
    {'base_part_relationship':{'kind':'alias_of'}},{'base_part_relationship':{}},
    {'base_part_relationship':None},
    {'description':'Slope Brick with Metallic Gold Pattern and Other Unclassified Material'},
    {'description':'Metallic Gold Pattern'}])
def test_stickers_nonprints_ambiguous_relationships_or_nonpattern_tails_do_not_get_exception(override):
    entry = dict(declared_print(),**override)
    with pytest.raises(rc.UnsupportedPart,match='material'):
        slope._assert_nominal_rigid_metadata(entry)


def test_actual3298p6t_still_requires_its_unproved_source_descendant():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set actual source catalog for printed-Metallic falsepositive regression')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3298p6t')
    slope._assert_nominal_rigid_metadata(entry)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed.*3298p6ts01'):
        slope.convert_hollow_prism_source(root,entry)
