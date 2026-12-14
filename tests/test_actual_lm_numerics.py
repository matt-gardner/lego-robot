"""CPU serialization/first-difference checks; never execute extra matmul probes."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SCRIPTS=Path(__file__).parents[1]/'scripts'


def module(name):
    spec=importlib.util.spec_from_file_location(name,SCRIPTS/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def test_raw_operand_roundtrip_preserves_negative_zero_and_bytes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    diagnostic=module('diagnose_actual_lm_numerics');probe=module('probe_actual_lm_matmul')
    original=np.asarray([1.,-0.,2.**-40],dtype=np.float64)
    info=diagnostic.encode(original);decoded=probe.decode(info)
    assert decoded.dtype==original.dtype and decoded.strides==original.strides
    assert decoded.tobytes()==original.tobytes()
    assert info['float64_hex'][1]=='-0x0.0p+0'
    assert info['all_finite']


def test_nonfinite_evidence_is_preserved_not_silently_removed():
    diagnostic=module('diagnose_actual_lm_numerics')
    data=np.asarray([np.nan,np.inf,-np.inf])
    result=diagnostic.encode(data)
    assert result['all_finite'] is False and result['values'] is None
    assert result['raw_bytes_hex']==data.tobytes().hex()
    assert result['float64_hex']==['nan','inf','-inf']


def test_corrupt_operand_or_stride_rejects_before_operator_call(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    diagnostic=module('diagnose_actual_lm_numerics');probe=module('probe_actual_lm_matmul')
    info=diagnostic.encode(np.asarray([1.,2.,3.]))
    bad=deepcopy(info);bad['raw_bytes_hex']='00'+bad['raw_bytes_hex'][2:]
    # First byte of1.0 is0 already; use a definite bit flip.
    raw=bytearray.fromhex(info['raw_bytes_hex']);raw[0]^=1;bad['raw_bytes_hex']=raw.hex()
    with pytest.raises(ValueError):probe.decode(bad)
    with pytest.raises(ValueError):probe.decode(dict(info,strides=[16]))
    minus_zero=diagnostic.encode(np.asarray([-0.]))
    plus_zero=diagnostic.encode(np.asarray([0.]))
    assert not diagnostic.raw_array_equal(minus_zero,plus_zero)


def test_first_difference_does_not_infer_FK_from_norms():
    d=module('diagnose_actual_lm_numerics');base=d.encode(np.asarray([1.,2.,3.]))
    order=['center_world','target_com_world','camera_position','right','up','forward','delta',
           'right_element_products','up_element_products','forward_element_products','matmul_xyz','dot_xyz']
    reference=dict(portable_state_canonical_sha256='same',qpos=base,compiled_camera={},FK_arrays={'xpos':base},
                   center_projection_operands={k:base for k in order},target_cells=[],bbox_projection_operands={})
    actual=deepcopy(reference)
    actual['center_projection_operands']['matmul_xyz']=d.encode(np.asarray([np.nextafter(1.,2.),2.,3.]))
    result=d.compare_linux(actual,reference)
    assert result['first_differing_intermediate']['path']=='matmul_xyz'
    assert result['input_or_FK_difference'] is False
    actual['FK_arrays']['xpos']=d.encode(np.asarray([0.,2.,3.]))
    result=d.compare_linux(actual,reference)
    assert result['first_differing_intermediate']['stage']=='FK_arrays'
    assert result['input_or_FK_difference'] is True
