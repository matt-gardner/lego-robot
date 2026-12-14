import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def protocol_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec = importlib.util.spec_from_file_location('owned_extended_sensor_protocol_test', ROOT/'scripts/qualify_extended_local_sensor.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_RGB_is_stacked_private_state_stays_metadata_not_actor_features(protocol_module):
    image = torch.zeros(3,240,320,dtype=torch.float32)
    private = {'PRIVATE_full_Rust_state':{'body_poses':[999.,888.,777.]},
               'target_body_origin_world_m':[999.,888.,777.], 'target_com_world_m':[1.,2.,3.],
               'center':{'camera_xyz_m':[1.,2.,3.]}, 'unoccluded_geometry_bbox_xyxy_px':[10.,20.,30.,40.]}
    batch, receipt = protocol_module.stack_public_RGB_only([image],[private])
    assert tuple(batch.shape) == (1,3,240,320)
    assert torch.equal(batch[0],image)
    assert receipt['public_assembly_keys'] == ['RGB']
    assert receipt['model_boundary_probed'] is False
    assert receipt['private_sensor_values_are_actor_features'] is False
    assert receipt['dynamic_oracle_command_boxes_used'] is False
    assert 'target_body_origin_world_m' not in receipt
    assert len(receipt['separate_PRIVATE_qualification_row_sha256']) == 1


def test_private_numeric_features_cannot_masquerade_as_RGB_tensor(protocol_module):
    with pytest.raises(ValueError,match='RGB'):
        protocol_module.stack_public_RGB_only([torch.tensor([1.,2.,3.])],[{'target_body_origin_world_m':[1.,2.,3.]}])
    with pytest.raises(ValueError):
        protocol_module.stack_public_RGB_only([torch.zeros(3,240,320)],[])


def test_all_input_paths_are_canonical_before_protocol_freeze(protocol_module):
    relative = SimpleNamespace(data=Path('.'),plugin_root=Path('outputs/packed-perspective-build-v3'),
                               helper=Path('outputs/live-wrist-r3-helper-v1/helper.so'),helper_receipt=Path('outputs/live-wrist-r3-helper-v1/build_receipt.json'),
                               local_baseline=Path('outputs/live-wrist-local-R3-FK-only28-v1/NEW-FK-only-local-R3-rows.jsonl'))
    absolute = SimpleNamespace(**{key:value.resolve() for key,value in vars(relative).items()})
    assert vars(protocol_module.normalized_args(relative)) == vars(protocol_module.normalized_args(absolute))


def test_new_protocol_stage_tripwires_restore_public_API(protocol_module):
    counts = protocol_module.stage_counts()
    original = mj.mj_step
    with protocol_module.fk_only(counts):
        with pytest.raises(AssertionError,match='Forbidden'):
            mj.mj_step(None,None)
    assert counts['mj_step'] == 1
    assert mj.mj_step is original
