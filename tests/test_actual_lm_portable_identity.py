from copy import deepcopy
import hashlib
import pytest
import so101.actual_lm_portable_identity as portable
from so101.actual_lm_appearance_audit import canonical,exact_identity_gate


def live(dtype):
    code={'uint8':('|u1','B','u'),'int8':('|i1','b','i')}[dtype]
    return dict(array_type='numpy.ndarray',dtype=dtype,dtype_str=code[0],dtype_char=code[1],dtype_kind=code[2],
        shape=[0],strides=[0],itemsize=1,elements=0,nbytes=0,C_contiguous=True,F_contiguous=True,
        bytes_sha256=portable.EMPTY_SHA)


@pytest.fixture
def specimen(monkeypatch):
    # Synthetic trusted 587-field unit reference; only the fingerprint constant
    # is test-patched. CLI has no override and pins the real immutable candidate.
    empty=dict(dtype='uint8',shape=[0],sha256=portable.EMPTY_SHA)
    expected=dict(plugin_attr=deepcopy(empty),nplugin=0,npluginattr=0,
        geom_vert=dict(dtype='float32',shape=[2,3],sha256='a'*64),
        cam_pos=dict(dtype='float64',shape=[1,3],sha256='a'*64),
        mat_rgba=dict(dtype='float32',shape=[2,4],sha256='a'*64),other_empty=deepcopy(empty))
    expected.update({f'field_{i}':0 for i in range(580)})
    assert len(expected)==587
    monkeypatch.setattr(portable,'EXPECTED_FIELDS_SHA',hashlib.sha256(canonical(expected).encode()).hexdigest())
    actual=deepcopy(expected);actual['plugin_attr']['dtype']='int8'
    return dict(expected=expected,actual=actual,linux_live=live('uint8'),mac_live=live('int8'),
        linux_population={'nplugin':0,'npluginattr':0},mac_population={'nplugin':0,'npluginattr':0},
        linux_declarations=deepcopy(portable.DECLARATIONS),mac_declarations=deepcopy(portable.DECLARATIONS),
        source_pins=deepcopy(portable.SOURCE_PINS))


def test_new_wrapper_pass_preserves_original_strict_failure_and_inputs(specimen):
    before=deepcopy(specimen)
    assert not exact_identity_gate(specimen['expected'],specimen['actual'])['passed']
    proof=portable.compare(**specimen)
    assert specimen==before
    assert proof['schema']=='actual-lm-absent-plugin-c-char-portable-identity-v1'
    assert proof['portable_representation_gate'] and proof['strict_typed_gate'] is False
    assert proof['exception']['field']=='plugin_attr' and proof['exception']['all_other_fields_exact']==586
    assert not proof['exception']['dtype_coercion_performed']
    assert not proof['dependent_Metal_authorized'] and not proof['training_ready']
    assert not exact_identity_gate(specimen['expected'],specimen['actual'])['passed']


@pytest.mark.parametrize('kind',['missing','extra','same_count_swap','geometry','camera','material','other_empty','non_plugin_type'])
def test_every_other_field_and_population_is_exact(specimen,kind):
    actual=specimen['actual']
    if kind=='missing':del actual['field_0']
    elif kind=='extra':actual['extra']=0
    elif kind=='same_count_swap':actual['renamed']=actual.pop('field_0')
    elif kind=='geometry':actual['geom_vert']['sha256']='b'*64
    elif kind=='camera':actual['cam_pos']['sha256']='b'*64
    elif kind=='material':actual['mat_rgba']['sha256']='b'*64
    elif kind=='other_empty':actual['other_empty']['dtype']='int8'
    else:actual['field_0']=0.0  # equal numerically, not type-identical
    with pytest.raises(ValueError):portable.compare(**specimen)


@pytest.mark.parametrize('key,value',[('shape',[1]),('shape',[False]),('shape',[0.0]),
    ('shape',(0,)),('sha256','0'*64),('dtype','float64'),('dtype','|i1'),('extra',1)])
def test_no_plugin_descriptor_broadening(specimen,key,value):
    specimen['actual']['plugin_attr'][key]=value
    with pytest.raises(ValueError):portable.compare(**specimen)


@pytest.mark.parametrize('key,value',[('array_type','bytes'),('itemsize',2),('itemsize',True),
    ('itemsize',1.0),('elements',1),('nbytes',1),('strides',[1]),('strides',[False]),
    ('C_contiguous',1),('F_contiguous',False),('dtype_char','B'),('dtype_kind','u'),
    ('dtype_str','<i1'),('bytes_sha256','0'*64),('shape',[1]),('extra',0)])
def test_live_itemsize_shape_hash_type_and_metadata_changes_reject(specimen,key,value):
    specimen['mac_live'][key]=value
    with pytest.raises(ValueError):portable.compare(**specimen)


@pytest.mark.parametrize('side,key,value',[(side,key,value) for side in ('linux_population','mac_population')
    for key in ('nplugin','npluginattr') for value in (1,False,0.0)])
def test_populated_or_mistyped_plugin_models_never_exempt(specimen,side,key,value):
    specimen[side][key]=value
    with pytest.raises(ValueError):portable.compare(**specimen)


@pytest.mark.parametrize('key',['candidate','manifest','inventory','xml','producer','scope','renderer','profile','renderer_dependency'])
def test_source_and_appearance_pins_cannot_change(specimen,key):
    specimen['source_pins'][key]='0'*64
    with pytest.raises(ValueError):portable.compare(**specimen)


def test_reference_rewrite_or_untrusted_matching_declarations_refused(specimen):
    specimen['expected']['mat_rgba']['sha256']='b'*64
    specimen['actual']['mat_rgba']['sha256']='b'*64
    with pytest.raises(ValueError,match='reference'):portable.compare(**specimen)


def test_matching_but_untrusted_declaration_hashes_still_refused(specimen):
    specimen['linux_declarations']['mjmodel.h']='0'*64
    specimen['mac_declarations']['mjmodel.h']='0'*64
    with pytest.raises(ValueError,match='provenance'):portable.compare(**specimen)


@pytest.mark.parametrize('kind',['tuple_shape','integer_subclass','nested_dict_subclass','nonfinite','cycle'])
def test_pure_API_rejects_non_JSON_aliases_before_canonical_hash(specimen,kind):
    if kind=='tuple_shape':
        for fields in (specimen['expected'],specimen['actual']):fields['cam_pos']['shape']=tuple(fields['cam_pos']['shape'])
    elif kind=='integer_subclass':
        class IntAlias(int):pass
        for fields in (specimen['expected'],specimen['actual']):fields['field_0']=IntAlias(0)
    elif kind=='nested_dict_subclass':
        class DictAlias(dict):pass
        for fields in (specimen['expected'],specimen['actual']):fields['cam_pos']=DictAlias(fields['cam_pos'])
    elif kind=='nonfinite':specimen['actual']['field_0']=float('nan')
    else:specimen['actual']['cycle']=specimen['actual']
    with pytest.raises(ValueError,match='JSON|Cyclic'):portable.compare(**specimen)


def test_no_live_descriptor_relabelling(specimen):
    specimen['linux_live']=live('int8')
    with pytest.raises(ValueError,match='original descriptor'):portable.compare(**specimen)
