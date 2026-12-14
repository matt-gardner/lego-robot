"""CPU-only opt-in R3 validation. No old producer/renderer/operator is patched."""
import ast
import importlib.util
from pathlib import Path
import struct
import numpy as np
import pytest
from so101.deterministic_r3 import load_r3_component,R3InputError,R3ResultError,R3DependencyError

SPEC=importlib.util.spec_from_file_location('r3_fixed_reference',Path(__file__).parents[1]/'scripts/r3_validation_fixtures.py')
reference=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(reference)
CASES=reference.fixtures()


@pytest.fixture(scope='session')
def r3(tmp_path_factory):
    path=Path(__file__).parents[1]/'scripts/build_r3_bitcopy.py'
    spec=importlib.util.spec_from_file_location('r3_owned_builder',path)
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    library,receipt=builder.build(tmp_path_factory.mktemp('r3-helper-root')/'owned-helper')
    return load_r3_component(library,receipt)


@pytest.mark.parametrize('case',CASES,ids=[c['name'] for c in CASES])
def test_exact_integer_component_against_independent_decimal_and_fraction(case,r3):
    a,b=case['a'],case['b']
    original_a=[reference.bits(v) for v in a];original_b=[reference.bits(v) for v in b]
    try:decimal=reference.decimal_oracle(a,b)
    except OverflowError:
        with pytest.raises(OverflowError):reference.fraction_oracle(a,b)
        with pytest.raises(R3ResultError):r3(a,b)
        assert case['expected'] in ('overflow',None)
    else:
        fraction=reference.fraction_oracle(a,b)
        result=r3(a,b)
        assert reference.bits(result)==reference.bits(decimal)==reference.bits(fraction)
        if case['expected'] is not None:assert reference.bits(result)==case['expected']
    assert [reference.bits(v) for v in a]==original_a
    assert [reference.bits(v) for v in b]==original_b


@pytest.mark.parametrize('bad',[1.,[1.,2.],[1.,2.,3.,4.],[[1.],[2.],[3.]],
    [1,2.,3.],[True,2.,3.],[np.float64(1.),2.,3.],[np.float32(1.),2.,3.],
    np.asarray([1.,2.,3.]),[float('inf'),0.,0.],[-float('inf'),0.,0.],
    [float('nan'),0.,0.],(x for x in (1.,2.,3.)),{'a':1.,'b':2.,'c':3.}])
def test_literal_vector_domain_rejects_without_coercion(bad,r3):
    with pytest.raises(R3InputError):r3(bad,[1.,1.,1.])
    with pytest.raises(R3InputError):r3([1.,1.,1.],bad)


def test_subclasses_and_signaling_nan_reject_without_value_repr_or_conversion(r3):
    class FloatAlias(float):
        def __float__(self):raise AssertionError('No coercion')
        def __repr__(self):raise AssertionError('No value formatting')
    class ListAlias(list):pass
    with pytest.raises(R3InputError):r3([FloatAlias(1.),0.,0.],[1.,1.,1.])
    with pytest.raises(R3InputError):r3(ListAlias([1.,0.,0.]),[1.,1.,1.])
    snan=struct.unpack('>d',bytes.fromhex('7ff0000000000001'))[0]
    with pytest.raises(R3InputError):r3([snan,0.,0.],[1.,1.,1.])


def test_list_and_tuple_are_explicit_containers_and_exact_zero_is_positive(r3):
    assert reference.bits(r3((1.,-1.,-0.),[1.,1.,1.]))=='0000000000000000'
    assert reference.bits(r3([-0.,-0.,-0.],(-1.,1.,1.)))=='0000000000000000'


def test_implementation_has_no_numpy_blas_or_oracle_dependency():
    import so101.deterministic_r3 as component
    tree=ast.parse(Path(component.__file__).read_text())
    imports=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):imports.extend(n.name for n in node.names)
        if isinstance(node,ast.ImportFrom):imports.append(node.module)
    assert set(imports)<={'__future__','struct','sys','sysconfig','hashlib','importlib.util','json','pathlib'}
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in
                   ('matmul','dot','einsum','seterr','set_num_threads') for n in ast.walk(tree))


@pytest.mark.parametrize('field,value',[('SOABI','wrong-ABI'),('EXT_SUFFIX','.wrong'),
    ('api','Stable ABI'),('source_sha256','0'*64),('library_sha256','0'*64),('actual_header_sha256',{})])
def test_owned_helper_dependency_mismatch_has_no_unsafe_fallback(r3,tmp_path,field,value):
    import json
    receipt=dict(r3.helper_provenance);receipt[field]=value
    path=tmp_path/'bad-build.json';path.write_text(json.dumps(receipt))
    with pytest.raises(R3DependencyError):load_r3_component(receipt['library_path'],path)


def test_proper_C_helper_is_explicit_full_API_and_does_not_convert_floats(r3):
    import so101.deterministic_r3 as component
    info=r3.helper_provenance['runtime_api_info']
    assert info['api']=='CPython full C API; not Stable ABI' and info['sizeof_double']==8
    assert len(r3.helper_provenance['actual_header_sha256'])==2
    c=Path(component.__file__).with_name('_r3_bitcopy.c').read_text()
    assert 'PyFloat_CheckExact' in c and 'memcpy' in c and '->ob_fval' in c
    assert 'PyFloat_AsDouble(' not in c and 'PyFloat_AS_DOUBLE(' not in c
    with pytest.raises(TypeError):r3._read_bits(1)


def test_fixed_population_is_predeclared_not_adaptive():
    assert reference.SEED==0x5233 and reference.RANDOM_CASES==64
    assert len(CASES)==96 and len({c['name'] for c in CASES})==96
    assert all(type(v) is float for c in CASES for v in c['a']+c['b'])
