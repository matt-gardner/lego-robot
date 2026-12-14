"""Producer-only candidate camera/identity/asset/source/boundary negative controls."""
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import pytest

from so101.teacher_wrist_candidate import (
    INVENTORY_SHA, compiled_fields, digest, load, require_hash, selected_rows,
    strict_camera, verify_assets, verify_identity, verify_labels,
)
from so101.rust_wrist_labels import calibration


def tiny_model():
    import mujoco as mj
    return mj.MjModel.from_xml_string('<mujoco><worldbody><camera name="wrist_cam" fovy="61"/><geom name="g" type="box" size=".01 .01 .01" rgba="1 0 0 1" group="2"/></worldbody></mujoco>')


@pytest.mark.parametrize('bad',['fov','resolution','pose','color','group'])
def test_meaningful_camera_and_compiled_appearance_changes_reject(tmp_path,bad):
    model=tiny_model();other=tiny_model()
    if bad in ('color','group'):
        path=tmp_path/'same.xml';path.write_text('<source/>')
        if bad=='color':other.geom_rgba[0,0]=.5
        else:other.geom_group[0]=3
        with pytest.raises(ValueError,match='Compiled'):verify_identity(path,path,model,other)
    else:
        camera={**calibration(model), 'position_m':[0.,0.,0.]}
        changed=deepcopy(camera)
        if bad=='fov':changed['fovy_deg']=45.
        if bad=='resolution':changed['width']=640
        if bad=='pose':changed['position_m'][0]=.0001
        with pytest.raises(ValueError,match='Camera'):strict_camera(changed,camera)


def test_camera_float_tolerance_is_not_type_coercion():
    a={'width':320,'position_m':[.1,.2,.3]};b=deepcopy(a)
    b['position_m'][0]=np.nextafter(.1,1.).item();strict_camera(a,b)
    b['width']=320.
    with pytest.raises(ValueError,match='type'):strict_camera(a,b)
    b=deepcopy(a);b['position_m'][0]=float('nan')
    with pytest.raises(ValueError):strict_camera(a,b)


def test_identity_requires_byte_exact_xml_and_asset_hash(tmp_path):
    original=tmp_path/'original.xml';copy=tmp_path/'copy.xml'
    original.write_text('<source/>');copy.write_text('<source group="3"/>')
    with pytest.raises(ValueError,match='byte-identical'):verify_identity(original,copy,tiny_model(),tiny_model())
    asset=tmp_path/'asset';asset.write_bytes(b'original mesh');expected=digest(asset)
    verify_assets([dict(path=str(asset),sha256=expected)])
    asset.write_bytes(b'changed mesh')
    with pytest.raises(ValueError,match='Source hash'):verify_assets([dict(path=str(asset),sha256=expected)])


@pytest.fixture(scope='module')
def actual():
    location=os.environ.get('LEGO_TEACHER_WRIST_CANDIDATE')
    if not location:pytest.skip('set LEGO_TEACHER_WRIST_CANDIDATE for the actual candidate contract audit')
    import mujoco as mj
    root=Path(location);meta=load(root/'candidate.json');manifest=load(root/'manifest.json')
    for name,info in manifest['artifacts'].items():require_hash(root/name,info['sha256'])
    inventory=load(meta['inventory']['path']);require_hash(meta['inventory']['path'],INVENTORY_SHA)
    source=Path(inventory['source_root'])/'attempt-004-rectangular-train'
    import json
    rows=[json.loads(line) for line in (source/'full-actual-frames.jsonl').read_text().splitlines()]
    episode=load(source/'episode-teacher.json');model=mj.MjModel.from_xml_path(str(root/'identity-visible-model.xml'))
    return root,meta,inventory,rows,episode,model


def test_actual_full_candidate_contract_and_bounded_sensor_proofs(actual):
    root,meta,inventory,rows,episode,model=actual
    selected=selected_rows(inventory)
    assert verify_labels(meta['labels'],selected,rows,model,episode)
    assert len(meta['labels'])==13 and len(meta['transitions'])==12
    assert [l['view']['tick'] for l in meta['labels']]==list(range(28600,31001,200))
    assert meta['population']['validation_candidate_transitions']==0
    assert meta['identity_visible_proof']['xml_byte_identical']
    assert meta['identity_visible_proof']['visual_group_changes']==[]
    assert meta['identity_visible_proof']['compiled_field_count']>500
    assert compiled_fields(model)==meta['identity_visible_proof']['all_compiled_fields']
    assert digest(root/'identity-visible-model.xml')==episode['scene']['xml_sha256']
    assert meta['consumer_readiness']['ready'] is False
    assert not meta['original_grades_changed'] and not meta['normalization_fit'] and not meta['optimizer_started']
    assert meta['dynamics_steps']==0 and not meta['bulk_rgb_dataset']
    proof=meta['bounded_software_sensor_proofs']
    assert [p['ordinal'] for p in proof]==[0,6,12]
    assert [p['tick'] for p in proof]==[28600,29800,31000]
    for sensor in proof:
        assert sensor['resolution']==[320,240] and sensor['target_pixels']==4244
        assert len(sensor['rays'])==16
        assert sensor['all_sampled_rays_target'] and sensor['all_sampled_depths_agree']
        assert all(ray['absolute_depth_error_m']<1e-6 for ray in sensor['rays'])
    reviews=meta['source_original_review']['original_observation_endpoints']
    assert [r['tick'] for r in reviews]==[28600,31000]
    assert all(r['original_actual_640_camera']['width']==640 and r['review_only'] for r in reviews)
    assert meta['source_intended_training_camera_contract']['width']==320
    assert 'source_static_camera' not in meta


@pytest.mark.parametrize('bad',['pose','source_pose','sourcehash','mask','history','transport','labelcount'])
def test_actual_candidate_negative_source_mask_pose_and_boundary_controls(actual,bad):
    _,meta,inventory,rows,episode,model=actual
    selected=selected_rows(inventory);labels=deepcopy(meta['labels'])
    if bad=='sourcehash':
        with pytest.raises(ValueError,match='Source hash'):require_hash(meta['inventory']['path'],'0'*64)
    elif bad in ('mask','history','transport'):
        altered=deepcopy(inventory)
        if bad=='mask':
            target=next(r for r in altered['rows'] if r['segment']=='attempt-003-new-family')
            target['scopes']['corrected_constant_hold'].update(candidate=True,loss_mask=True)
        else:
            old=next(r for r in altered['rows'] if r['segment']=='attempt-004-rectangular-train' and r['source_index']==143)
            old['source_index']=142 if bad=='history' else 155
        with pytest.raises(ValueError):selected_rows(altered)
    else:
        if bad=='pose':labels[0]['view']['camera']['position_m'][0]+=.001
        if bad=='source_pose':
            rows=deepcopy(rows);rows[143]['pre']['body_poses_xyz_wxyz'][0][0]+=.001
        if bad=='labelcount':labels.pop()
        with pytest.raises(ValueError):verify_labels(labels,selected,rows,model,episode)
