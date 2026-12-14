import pytest
from so101.actual_lm_live_appearance import selected_helpers,differences,PORTABLE_SHA,FIXED


def test_selected_pinned_function_AST_does_not_execute_collection_entrypoint(tmp_path):
    path=tmp_path/'helper.py'
    path.write_text('def calibration(value):\n    return value+WIDTH+HEIGHT\n\nraise RuntimeError("collection forbidden")\n')
    namespace,proof=selected_helpers(path,('calibration',))
    assert namespace['calibration'](1)==561
    assert len(proof['calibration'])==64


def test_box_helper_dependency_is_scoped_without_global_module_patch(tmp_path):
    import sys,builtins
    from types import SimpleNamespace
    name='so101.test_only_missing_dependency'
    assert name not in sys.modules
    original=builtins.__import__
    path=tmp_path/'helper.py'
    path.write_text('def calibration(value):\n    from so101.test_only_missing_dependency import exact_cell\n    return exact_cell(value)\n')
    namespace,_=selected_helpers(path,('calibration',),{name:SimpleNamespace(exact_cell=lambda x: x*2)})
    assert namespace['calibration'](7)==14
    assert name not in sys.modules and builtins.__import__ is original


def test_missing_helper_name_fails_instead_of_fallback(tmp_path):
    path=tmp_path/'helper.py';path.write_text('def other(): return 1\n')
    with pytest.raises(ValueError,match='function set'):selected_helpers(path,('calibration',))


def test_noncamera_labels_have_no_implicit_floating_tolerance():
    changed=differences({'depth_m':.1},{'depth_m':.1+1e-14})
    assert len(changed)==1 and changed[0]['path']=='.depth_m'
    assert 0<changed[0]['absolute_delta']<1e-12
    assert differences({'visible':False},{'visible':0})


def test_source_box_and_mesh_numpy_kind_checks_do_not_use_enum_tuple_dispatch():
    import numpy as np
    from so101.actual_lm_live_appearance import is_explicit_catalog_cell
    assert is_explicit_catalog_cell(np.int32(6))
    assert is_explicit_catalog_cell(np.int32(7))
    assert not is_explicit_catalog_cell(np.int32(2))


def test_fixed_immutable_prerequisite_and_sensor_population():
    assert PORTABLE_SHA=='3a89a944097ea25cd2170c84cd31471efa9fdbde75bce7c0fa070c3c06d0446d'
    assert FIXED==[0,6,12]
