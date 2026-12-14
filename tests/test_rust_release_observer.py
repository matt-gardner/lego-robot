"""Independent exact jaw separation controls, no native or MuJoCo dynamics."""
from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco as mj
import pytest

from so101.rust_release_observer import ReleaseObserver


def fixture():
    root = ET.Element('mujoco')
    body = ET.SubElement(root, 'worldbody')
    ET.SubElement(body, 'geom', name='table', type='plane', size='1 1 .01', pos='0 0 -.003')
    for i in range(6):
        body = ET.SubElement(body, 'body', name=f'link{i}', pos='.02 0 '+('.01' if i == 0 else '0'))
        ET.SubElement(body, 'joint', name=f'joint{i}', axis='0 0 1')
        ET.SubElement(body, 'geom', name=f'jaw{i}', type='box', size='.005 .005 .005', mass='.01')
    camera = ET.SubElement(root.find(".//body[@name='link4']"), 'body', name='welded_camera', pos='0 0 .03')
    ET.SubElement(camera, 'geom', name='physical_welded_camera', type='box', size='.005 .005 .005', mass='.001')
    ET.SubElement(camera, 'geom', name='visual_only_camera', type='box', size='.1 .1 .1', contype='0', conaffinity='0', mass='0')
    target = ET.SubElement(root.find('worldbody'), 'body', name='target_0', pos='.15 0 .01')
    ET.SubElement(target, 'freejoint')
    ET.SubElement(target, 'geom', name='target_cell', type='box', size='.005 .005 .005', mass='.001')
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    names = [f'link{i}' for i in range(6)]
    state = dict(joint_positions_rad=data.qpos[:6].tolist(),
        body_poses_xyz_wxyz=[data.qpos[6:13].tolist()],
        arm_poses_xyz_wxyz=[[*data.xpos[model.body(n).id], *data.xquat[model.body(n).id]] for n in names])
    mapping = dict(joint_names=[f'joint{i}' for i in range(6)],
        body_names=['target_0'], qpos_offsets=[6], link_names=names)
    return model, data, mapping, state


def test_exact_positive_jaw_separation_and_actual_table_plane(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('no dynamics in geometry observer')
    monkeypatch.setattr(mj, 'mj_step', forbidden)
    model, data, mapping, state = fixture()
    observer = ReleaseObserver(model, data, mapping, 'target_0')
    result = observer.measure(state)
    assert result['target_jaw_separation_lower_bounds_m'] == pytest.approx([.04, .02])
    assert result['target_table_plane_gap_m'] == pytest.approx(.008)
    assert set(observer.jaw_geoms[0]) == {model.geom('jaw4').id, model.geom('physical_welded_camera').id}
    assert observer.jaw_geoms[1] == [model.geom('jaw5').id]
    assert model.geom('visual_only_camera').id not in observer.jaw_geoms[0]
    # A target penetrating moving jaw must not be called released even with no load sensor.
    contact = deepcopy(state)
    contact['body_poses_xyz_wxyz'][0][0] = .12
    result = observer.measure(contact)
    assert result['target_jaw_separation_lower_bounds_m'][1] == pytest.approx(0.)
    contact['body_poses_xyz_wxyz'][0][0] = .125
    result = observer.measure(contact)
    assert result['target_jaw_separation_lower_bounds_m'][1] == pytest.approx(0.)
    contact['body_poses_xyz_wxyz'][0][0] = .10
    result = observer.measure(contact)
    assert result['target_jaw_separation_lower_bounds_m'][0] == pytest.approx(0.)
