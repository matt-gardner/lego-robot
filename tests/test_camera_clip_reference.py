import mujoco as mj
import pytest

from so101.camera_clip_reference import clipped_target_roi
from so101.camera_geometry_audit import GeometryAudit
from so101.live_wrist_controls import controls


def test_exact_frustum_clipping_gives_independent_near_crossing_roi_not_label_bbox():
    pytest.importorskip('mpmath')
    control = next(c for c in controls() if c['name'] == 'near_clip_crossing')
    model = mj.MjModel.from_xml_string(control['xml'])
    reference = GeometryAudit(80)
    independent = reference.forward(model, model.qpos0)
    result = clipped_target_roi(model, independent, model.body('target').id, model.camera('wrist_cam').id,
                                reference, min(float(model.vis.map.znear*model.stat.extent), .02), float(model.vis.map.zfar*model.stat.extent))
    assert result['xyxy'] == [107, 67, 213, 173]
    assert result['triangles'] == 12
    assert 0 < result['surviving_polygons'] < result['triangles']
    assert 'UNOCCLUDED' in result['status']
    assert result['visibility'].startswith('not_established')


def test_behind_camera_target_has_no_favorable_roi_fallback():
    pytest.importorskip('mpmath')
    control = next(c for c in controls() if c['name'] == 'opaque_occlusion')
    model = mj.MjModel.from_xml_string(control['xml'])
    qpos = model.qpos0.copy()
    qpos[8] = .2  # Actual target worldZ above the camera, not a foreign FK operand.
    reference = GeometryAudit(80)
    result = clipped_target_roi(model, reference.forward(model, qpos), model.body('target').id, 0, reference, .02, 1.)
    assert result['xyxy'] is None
    assert result['surviving_polygons'] == 0
    assert 'unqualified_ROI' in result['status']


def test_image_boundary_clip_remains_explicitly_geometric_not_visibility():
    pytest.importorskip('mpmath')
    control = next(c for c in controls() if c['name'] == 'target_image_boundary')
    model = mj.MjModel.from_xml_string(control['xml'])
    reference = GeometryAudit(80)
    result = clipped_target_roi(model, reference.forward(model, model.qpos0), model.body('target').id, 0, reference, .02, 1.)
    assert result['xyxy'][0] == 0
    assert 0 < result['xyxy'][2] < 30
    assert result['unclipped_image_bbox'][0] < 0 < result['unclipped_image_bbox'][2]
    assert result['visibility'].startswith('not_established')


@pytest.mark.parametrize('near,far', [(0.,1.), (.1,.1), (.2,.1)])
def test_invalid_clipping_domain_fails(near, far):
    reference = GeometryAudit(80)
    with pytest.raises(ValueError):
        clipped_target_roi(None, None, None, None, reference, near, far)
