"""Two-window candidate003 guards; no proof rerendering in tests."""
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import pytest
from so101.teacher_scope_inventory import chunk_allowed,load,tape
from so101.teacher_wrist_candidate import strict_camera,verify_identity,require_hash
from so101.teacher_wrist_candidate_v3 import (
    ALLOWED,INVENTORY_SHA,preflight,select_windows,verify_portable_labels,bounded_ordinals,derive,
)


@pytest.fixture(scope='module')
def prepared():
    path=os.environ.get('LEGO_WRIST003_INVENTORY')
    if not path:pytest.skip('set LEGO_WRIST003_INVENTORY for actual inventory002 preflight')
    return preflight(Path(path))


def test_two_exact_windows_and_full_population_before_any_render(prepared):
    assert set(prepared['windows'])==set(ALLOWED)
    assert sum(len(w['transitions']) for w in prepared['windows'].values())==24
    assert sum(len(w['labels']) for w in prepared['windows'].values())==26
    for key,window in prepared['windows'].items():
        assert window['split']==ALLOWED[key]
        assert window['fixed_sensor_ordinals']==[0,6,12]
        assert all(r['inventory_row']['temporal_group']==key for r in window['transitions'])
        assert all(r['inventory_row']['scopes']['corrected_constant_hold']['loss_mask'] for r in window['transitions'])
        assert all(r['original_actual_640_camera']['width']==640 for r in window['source_original_reviews'])
        assert all(label['view']['camera']['width']==320 for label in window['labels'])
    rows=prepared['inventory']['rows']
    for key in ALLOWED:
        start=next(i for i,r in enumerate(rows) if r['window_id']==key)
        assert chunk_allowed(rows,start,1,12)
        assert not chunk_allowed(rows,start,4,1)
        assert not chunk_allowed(rows,start,1,13)


@pytest.mark.parametrize('bad',['mask_promotion','partial_window','history','outside_target','family','split'])
def test_inventory_population_mutations_reject(prepared,bad):
    inventory=deepcopy(prepared['inventory']);parent=prepared['parent']
    rows=inventory['rows'];new=[r for r in rows if r['segment']=='attempt-005-corrected-hold-validation']
    hold=next(r for r in new if r['decision_id']==19)
    if bad=='mask_promotion':new[0]['scopes']['corrected_constant_hold'].update(candidate=True,loss_mask=True)
    if bad=='partial_window':hold['scopes']['corrected_constant_hold'].update(candidate=False,loss_mask=False)
    if bad=='history':hold['source_index']=118
    if bad=='outside_target':new[-1]['source_index']=131
    if bad=='family':hold['family_id']='renamed'
    if bad=='split':hold['split']='train'
    with pytest.raises(ValueError):select_windows(inventory,parent)


@pytest.mark.parametrize('bad',['camera_pose','fov','resolution','portable_pose','state_hash','cross_model','missing_state'])
def test_pose_calibration_and_cross_model_changes_reject(prepared,bad):
    key='attempt-005-corrected-hold-validation:19';window=prepared['windows'][key]
    labels=deepcopy(window['labels']);selected=prepared['selected'][key];runtime=prepared['runtime'][key]
    source=tape(Path(prepared['inventory']['source_root'])/window['source_segment']/'full-actual-frames.jsonl')
    if bad=='camera_pose':labels[0]['view']['camera']['position_m'][0]+=.001
    if bad=='fov':labels[0]['view']['camera']['fovy_deg']=45.
    if bad=='resolution':labels[0]['view']['camera']['width']=640
    if bad=='portable_pose':labels[0]['portable_state']['body_poses_xyz_wxyz'][0][0]+=.001
    if bad=='state_hash':labels[0]['source_state_sha256']='0'*64
    if bad=='cross_model':labels=deepcopy(prepared['windows']['attempt-004-rectangular-train:23']['labels'])
    if bad=='missing_state':labels.pop()
    with pytest.raises(ValueError):verify_portable_labels(labels,selected,source,runtime['original'],runtime['episode'])


@pytest.mark.parametrize('bad',['color','group','asset_vertices'])
def test_original_compiled_identity_changes_reject_without_render(prepared,bad):
    import mujoco as mj
    runtime=prepared['runtime']['attempt-005-corrected-hold-validation:19'];xml=runtime['xml']
    changed=mj.MjModel.from_xml_path(str(xml));target=changed.body('target_0').id
    geom=int(np.flatnonzero(changed.geom_bodyid==target)[0])
    if bad=='color':changed.geom_rgba[geom,0]=.5
    if bad=='group':changed.geom_group[geom]=3
    if bad=='asset_vertices':changed.mesh_vert[0,0]+=.0001
    with pytest.raises(ValueError,match='Compiled'):verify_identity(xml,xml,runtime['original'],changed)


def test_source_hash_tolerance_fixed_selection_and_immutable_output(prepared,tmp_path):
    inventory_path=Path(os.environ['LEGO_WRIST003_INVENTORY'])
    with pytest.raises(ValueError,match='Source hash'):require_hash(inventory_path,'0'*64)
    camera=deepcopy(prepared['windows']['attempt-004-rectangular-train:23']['labels'][0]['view']['camera'])
    next_camera=deepcopy(camera);next_camera['position_m'][0]=np.nextafter(next_camera['position_m'][0],1.).item()
    strict_camera(camera,next_camera)
    with pytest.raises(ValueError):bounded_ordinals(12)
    with pytest.raises(FileExistsError):derive(inventory_path,tmp_path)


def test_failed_preflight_stops_all_dependent_proof(tmp_path,monkeypatch):
    import so101.teacher_wrist_candidate_v3 as producer
    output=tmp_path/'must-not-exist';called=[]
    def failure(*args):raise ValueError('Original source identity mismatch')
    monkeypatch.setattr(producer,'preflight',failure)
    monkeypatch.setattr(producer,'sensor_proof',lambda *args,**kwargs:called.append(True))
    with pytest.raises(ValueError,match='identity mismatch'):producer.derive(tmp_path/'unused',output)
    assert not output.exists() and called==[]


def test_published_candidate003_no_rerender(prepared):
    path=os.environ.get('LEGO_TEACHER_WRIST_CANDIDATE003')
    if not path:pytest.skip('set LEGO_TEACHER_WRIST_CANDIDATE003 for immutable output/sensor audit')
    import mujoco as mj
    root=Path(path);manifest=load(root/'manifest.json');metadata=load(root/'candidate.json')
    require_hash(Path(metadata['scope_inventory']['path']),INVENTORY_SHA)
    for name,info in manifest['artifacts'].items():require_hash(root/name,info['sha256'])
    assert metadata['population']==dict(candidate_transitions=24,unique_endpoint_states=26,candidate_families=2,
        by_split={'train':{'transitions':12,'endpoints':13},'validation':{'transitions':12,'endpoints':13}},software_sensor_proofs=6)
    assert not metadata['consumer_readiness']['ready'] and not metadata['readiness_promoted']
    assert metadata['dynamics_steps']==metadata['new_teacher_actions']==0
    assert not metadata['normalization_fit'] and not metadata['optimizer_started'] and not metadata['bulk_rgb_dataset']
    for key,original in prepared['windows'].items():
        window=metadata['windows'][key]
        for field in original:assert window[field]==original[field],(key,field)
        runtime=prepared['runtime'][key];model=mj.MjModel.from_xml_path(str(root/window['candidate_visual_model']['path']))
        identity=verify_identity(runtime['xml'],root/window['candidate_visual_model']['path'],runtime['original'],model)
        assert window['identity_visible_proof']==identity
        assert window['identity_visible_proof']['visual_group_changes']==[]
        proof=window['bounded_software_sensor_proofs'];assert [p['ordinal'] for p in proof]==[0,6,12]
        for sensor in proof:
            seg=np.load(root/sensor['files']['segmentation.npy']['path']);target=model.body('target_0').id
            geoms=np.flatnonzero(model.geom_bodyid==target)
            pixels=np.isin(seg[:,:,0],geoms)&(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))
            assert sensor['target_pixels']==int(pixels.sum())
            assert sensor['resolution']==[320,240]
            if not pixels.any():
                assert sensor['target_visibility']=='zero_or_occluded' and not sensor['rays']
            else:
                assert sensor['target_visibility']=='measured_positive_segmentation' and len(sensor['rays'])==16
                assert sensor['all_sampled_rays_target'] and sensor['all_sampled_depths_agree']
        source=tape(Path(prepared['inventory']['source_root'])/window['source_segment']/'full-actual-frames.jsonl')
        assert verify_portable_labels(window['labels'],prepared['selected'][key],source,model,runtime['episode'])
