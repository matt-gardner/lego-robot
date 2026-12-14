"""A line-only descendant today cannot silently gain faces in a known recipe."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import types

import numpy as np
import pytest

from so101 import rust_catalog as rc

FLAGS=dict(structural_family=True,hollow_shell_family=True,stepped_shell_family=True,
    underside_pin_family=True,cut_ceiling_family=True,top_hollow_stud_family=True,protruding_tube_family=True)
EDGE='source/ldraw/p/4-4edge.dat'
EDGE_SHA='54a52196e421fd1717d291ff52ea57553b1fb238907c1678cc1f1a84c698b1da'
# Explicit closed tetrahedron outside the original radius-one line primitive.
TETRA=('\n0 QA closed tetrahedron\n'
    '3 16 3 0 0 3 1 0 4 0 0\n'
    '3 16 3 0 0 4 0 0 3 0 1\n'
    '3 16 3 0 0 3 0 1 3 1 0\n'
    '3 16 4 0 0 3 1 0 3 0 1\n')


@pytest.fixture(scope='module')
def source_catalog():
    value=os.environ.get('RUST_CATALOG_SOURCE')
    if not value: pytest.skip('set RUST_CATALOG_SOURCE for actual dependency-contract controls')
    root=Path(value)
    return root,{e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}


def copy_tree(root,entry,target):
    for dep in rc.provenance_tree(root,entry)['dependencies']:
        path=target/dep['path']; path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/dep['path'],path)


def test_every_known_positive_recipe_descendant_has_an_explicit_matching_identity(source_catalog):
    root,_=source_catalog
    pins=dict(rc.CONSTRUCTIVE_PRIMITIVES)
    pins.update((rc.UNDERSIDE_PIN_PRIMITIVE,rc.TOP_HOLLOW_STUD_PRIMITIVE,rc.TOP_HOLLOW_STUD_RING))
    assert pins[EDGE]==EDGE_SHA==rc.digest(root/EDGE)
    assert not any(line.split()[:1] in (['1'],['3'],['4']) for line in (root/EDGE).read_text().splitlines())
    for name in ('stud.dat','stud2.dat','stud3.dat','stud4.dat'):
        path='source/ldraw/p/'+name
        tree=rc.provenance_tree(root,{'source':{'path':path,'sha256':pins[path]}})
        deps={d['path']:d for d in tree['dependencies']}
        assert EDGE in deps
        for relative,dep in deps.items():
            assert relative in pins,(name,'unguarded descendant',relative)
            assert dep['sha256']==pins[relative]==rc.digest(root/relative)


@pytest.mark.parametrize('part_id',['3004p01','134','3068bp00','19729p00'])
@pytest.mark.parametrize('mutation',['closed_tetrahedron','changed_line_only_identity'])
def test_edge_face_injection_and_line_only_identity_changes_reject(source_catalog,tmp_path,part_id,mutation):
    root,entries=source_catalog; entry=entries[part_id]
    copy_tree(root,entry,tmp_path)
    path=tmp_path/EDGE
    raw=path.read_text()
    if mutation=='closed_tetrahedron':
        raw+=TETRA
    else:
        old='2 24 1 0 0 0.9239 0 0.3827'
        assert old in raw
        raw=raw.replace(old,'2 24 1.01 0 0 0.9239 0 0.3827')
        assert not any(line.split()[:1] in (['3'],['4']) for line in raw.splitlines())
    path.write_text(raw)
    assert rc.digest(tmp_path/entry['source']['path'])==entry['source']['sha256']
    assert rc.digest(path)!=EDGE_SHA
    with pytest.raises(rc.UnsupportedPart,match='unsupported constructive primitive identity: source/ldraw/p/4-4edge.dat'):
        rc.source_primitive_reference(tmp_path,entry,**FLAGS)


@pytest.mark.parametrize('child_faces',[False,True])
def test_unknown_transitive_descendant_fails_closed_even_after_reviewed_parent_hash_update(source_catalog,tmp_path,monkeypatch,child_faces):
    root,entries=source_catalog; entry=entries['19729p00']
    copy_tree(root,entry,tmp_path)
    edge=tmp_path/EDGE
    edge.write_text(edge.read_text()+'\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 unguarded-qa.dat\n')
    child=tmp_path/'source/ldraw/p/unguarded-qa.dat'
    child.write_text('0 QA unguarded descendant\n'+(TETRA if child_faces else '2 24 0 0 0 1 0 0\n'))
    # Simulate a future parent identity update that accidentally omits its new
    # descendant contract. This is not a source-data permission to update pins.
    monkeypatch.setitem(rc.CONSTRUCTIVE_PRIMITIVES,EDGE,rc.digest(edge))
    with pytest.raises(rc.UnsupportedPart,match='unguarded constructive positive-primitive descendant: source/ldraw/p/unguarded-qa.dat'):
        rc.source_primitive_reference(tmp_path,entry,**FLAGS)


def test_shadowed_descendant_path_fails_closed_without_any_parent_byte_change(source_catalog,tmp_path):
    root,entries=source_catalog; entry=entries['19729p00']; copy_tree(root,entry,tmp_path)
    # The existing library resolver tries parts/ before p/. A new shadow file
    # must not bypass the p/ edge identity simply because the parent is intact.
    shadow=tmp_path/'source/ldraw/parts/4-4edge.dat'
    shadow.write_text((tmp_path/EDGE).read_text()+TETRA)
    parent=tmp_path/'source/ldraw/p/stud4.dat'
    assert rc.digest(parent)==rc.CONSTRUCTIVE_PRIMITIVES['source/ldraw/p/stud4.dat']
    with pytest.raises(rc.UnsupportedPart,match='unguarded constructive positive-primitive descendant: source/ldraw/parts/4-4edge.dat'):
        rc.source_primitive_reference(tmp_path,entry,**FLAGS)


def test_pinned_volumetric_dependency_still_rejects_the_same_closed_face_injection(source_catalog,tmp_path):
    root,entries=source_catalog; entry=entries['19729p00']; copy_tree(root,entry,tmp_path)
    cylinder=tmp_path/'source/ldraw/p/4-4cyli.dat'
    cylinder.write_text(cylinder.read_text()+TETRA)
    with pytest.raises(rc.UnsupportedPart,match='unsupported constructive primitive identity: source/ldraw/p/4-4cyli.dat'):
        rc.source_primitive_reference(tmp_path,entry,**FLAGS)


def test_all_pre_hardening_proved_geometry_and_reference_are_exactly_unchanged_if_requested(source_catalog):
    value=os.environ.get('RUST_CATALOG_PROTRUDING_SCAN')
    if not value: pytest.skip('set existing protruding scan for regression-only exact old/new comparison')
    root,entries=source_catalog
    scan=json.loads((Path(value)/'structural-scan.json').read_text())
    proved=[r for r in scan['entries'] if r['status']=='structure_proved']
    assert len(proved)==1491
    repository=Path(__file__).resolve().parents[1]
    baseline=types.ModuleType('retained_catalog_369d8eb')
    text=subprocess.check_output(['git','show','369d8eb:src/so101/rust_catalog.py'],cwd=repository).decode()
    exec(compile(text,'<retained-369d8eb>','exec'),baseline.__dict__)
    for row in proved:
        entry=entries[row['part_id']]
        old=baseline.source_primitive_reference(root,entry,**FLAGS)
        new=rc.source_primitive_reference(root,entry,**FLAGS)
        assert baseline.constructive_cells(old)==rc.constructive_cells(new),row['part_id']
        old_triangles,new_triangles=old.pop('triangles'),new.pop('triangles')
        assert np.array_equal(old_triangles,new_triangles),row['part_id']
        assert old==new,row['part_id']  # includes all exact source/provenance metadata
        # Restore its OWN source reference, not the baseline or candidate cells.
        # This replays existing positives, never inventories/proves new IDs.
        new['triangles']=new_triangles
        assert rc.structural_family_summary(new)['physical_geometry_family_key']==row['structure']['physical_geometry_family_key']
