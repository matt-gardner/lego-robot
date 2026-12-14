from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
from so101.actual_lm_appearance_audit import (local_path,verify_reference,compiled_fields,
                                             exact_identity_gate,field_differences,load)


def test_portable_data_refs_are_not_mutated_and_escape_fails(tmp_path):
    root=tmp_path/'lego-robot-data';root.mkdir()
    name='/mnt/dockyard/lego-robot-data/outputs/model.xml'
    assert local_path(name,root)==root/'outputs/model.xml'
    assert name=='/mnt/dockyard/lego-robot-data/outputs/model.xml'
    with pytest.raises(ValueError):local_path('../secret',root,root)
    with pytest.raises(ValueError):local_path('/unapproved/secret',root)
    outside=tmp_path/'outside';outside.mkdir();(root/'escape').symlink_to(outside,target_is_directory=True)
    with pytest.raises(ValueError):local_path('escape/token',root,root)


def test_hash_size_and_conflicting_reference_fail_closed(tmp_path):
    root=tmp_path/'lego-robot-data';root.mkdir()
    file=root/'artifact';file.write_bytes(b'actual immutable bytes')
    ref={'path':'artifact','sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':22}
    seen={};assert verify_reference(ref,root,root,seen)==file
    assert verify_reference(ref,root,root,seen)==file
    with pytest.raises(ValueError):verify_reference(dict(ref,sha256='0'*64),root,root,seen)
    with pytest.raises(ValueError):verify_reference(dict(ref,bytes=999),root,root,{})


def test_every_compiled_field_including_one_ULP_or_name_difference_blocks():
    source=SimpleNamespace(mesh_vert=np.array([1.],dtype=np.float64),nq=13,names=b'unchanged',scalar=1.)
    expected=compiled_fields(source)
    assert exact_identity_gate(expected,compiled_fields(source))['passed']
    source.mesh_vert[0]=np.nextafter(1.,2.)
    source.scalar=np.nextafter(1.,2.).item()
    actual=compiled_fields(source)
    gate=exact_identity_gate(expected,actual)
    assert not gate['passed']
    assert {d['field'] for d in gate['differences']}=={'mesh_vert','scalar'}
    by_name={d['field']:d for d in gate['differences']}
    assert by_name['scalar']['ULP_difference']==1
    assert by_name['mesh_vert']['ULP_difference'] is None
    assert 'not numeric values' in by_name['mesh_vert']['ULP_scope']
    source.names=b'changed'
    assert 'names' in {d['field'] for d in field_differences(expected,compiled_fields(source))}


def test_empty_integer_dtype_difference_blocks_even_with_equal_bytes():
    expected=compiled_fields(SimpleNamespace(plugin_attr=np.empty(0,dtype=np.uint8)))
    actual=compiled_fields(SimpleNamespace(plugin_attr=np.empty(0,dtype=np.int8)))
    assert expected['plugin_attr']['sha256']==actual['plugin_attr']['sha256']
    gate=exact_identity_gate(expected,actual)
    assert not gate['passed'] and len(gate['differences'])==1
    diff=gate['differences'][0]
    assert diff['field']=='plugin_attr' and diff['ULP_difference'] is None
    assert diff['expected']['dtype']=='uint8' and diff['actual']['dtype']=='int8'
    assert diff['expected']['shape']==diff['actual']['shape']==[0]


def test_nonfinite_JSON_is_not_accepted(tmp_path):
    path=tmp_path/'bad.json';path.write_text('{"calibration":NaN}')
    with pytest.raises(ValueError,match='Nonfinite'):load(path)
