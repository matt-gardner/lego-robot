import ast
import importlib.util
from pathlib import Path
import warnings

import mujoco as mj
import numpy as np
import pytest

from so101.deterministic_r3 import load_r3_component
from so101.live_wrist_sensor import (BoundaryUncertainty, LiveWristSensor, SCHEMA,
                                      SensorDomainError, data_binding)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def r3(tmp_path_factory):
    existing = ROOT/"outputs/live-wrist-r3-helper-v1"
    if existing.is_dir():
        library, receipt = next(existing.glob("*.so")), existing/"build_receipt.json"
    else:
        spec = importlib.util.spec_from_file_location("live_sensor_owned_helper_builder", ROOT/"scripts/build_r3_bitcopy.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        library, receipt = module.build(tmp_path_factory.mktemp("live-sensor-helper")/"owned-helper")
    return load_r3_component(library, receipt)


def scene(depth=.1, half=.001, x=0.):
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <camera name="wrist_cam" pos="0 0 .1" fovy="90"/>
      <body name="target" pos="{x} 0 {.1-depth}"><freejoint/><geom type="box" size="{half} {half} {half}" group="2"/></body>
      </worldbody></mujoco>''')
    model.stat.extent = 1.
    model.vis.map.znear, model.vis.map.zfar = .02, 1.
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def capture(r3, *, depth=.1, half=.001, x=0.):
    model, data = scene(depth, half, x)
    sensor = LiveWristSensor(model, "target", r3, BoundaryUncertainty(1e-9, 1e-3, "TEST_ONLY explicit experimental envelope"))
    row = sensor.capture(data, frame_identity={"frame_index": 0, "source_state": "actual-test-state"}, expected_binding=data_binding(data))
    return model, data, sensor, row


def test_analytic_projection_uses_new_schema_actual_data_and_no_visibility_claim(r3):
    model, data, sensor, row = capture(r3)
    assert row["schema"] == SCHEMA
    assert row["center"]["uv_px"] == [160., 120.]
    assert row["center"]["optical_depth_m"] == pytest.approx(.1)
    assert row["center_frustum_membership"] is True
    assert row["boundary_uncertainty_flags"] == []
    assert row["bounds_status"] == "unoccluded_geometry_bound_only"
    assert row["visibility"] == "unresolved_without_actual_occlusion_or_segmentation_evidence"
    assert row["target_vertices"] == 8
    assert row["admitted"] is False and row["historical_gate_cleared"] is False and row["historical_labels_changed"] is False
    assert row["actual_local_fk_binding"] == data_binding(data)
    assert "center_valid" not in row  # Never rewrite the old boolean contract.


def test_near_boundary_is_unresolved_not_rounded_into_favorable_boolean(r3):
    _, _, _, row = capture(r3, depth=.02)
    assert row["center_frustum_membership"] is None
    assert "center:near_plane_uncertainty" in row["boundary_uncertainty_flags"]
    assert row["unoccluded_geometry_bbox_xyxy_px"] is None
    assert "geometry:geometry_frustum_crossing" in row["boundary_uncertainty_flags"]


def test_geometry_frustum_crossing_does_not_invent_center_uncertainty(r3):
    _, _, _, row = capture(r3, depth=.04, half=.03)
    assert row["center_frustum_membership"] is True
    assert row["decision_uncertainty"]["center"] == []
    assert "geometry_frustum_crossing" in row["decision_uncertainty"]["target_geometry"]
    assert row["image_clipped_geometry_bbox_xyxy_px"] is None


@pytest.mark.parametrize("depth", [0., -.01])
def test_zero_or_behind_depth_is_guarded_without_warning_suppression(r3, depth):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, _, row = capture(r3, depth=depth)
    assert row["center"]["uv_px"] is None
    assert row["center_frustum_membership"] is None
    assert row["bounds_status"] == "projection_domain_requires_clipping_or_visibility_evidence"
    assert "center:projection_domain_unresolved" in row["boundary_uncertainty_flags"]


def test_image_boundary_is_explicit_unresolved(r3):
    _, _, _, row = capture(r3, x=-160*.1/120)
    assert abs(row["center"]["uv_px"][0]) < 1e-12
    assert row["center_frustum_membership"] is None
    assert "center:image_boundary_uncertainty" in row["boundary_uncertainty_flags"]


def test_far_boundary_is_explicit_unresolved(r3):
    _, _, _, row = capture(r3, depth=1.)
    assert "center:far_plane_uncertainty" in row["boundary_uncertainty_flags"]
    assert row["center_frustum_membership"] is None


def test_stale_qpos_and_body_center_bindings_fail_closed(r3):
    model, data, sensor, _ = capture(r3)
    binding = data_binding(data)
    data.qpos[0] += .001
    with pytest.raises(SensorDomainError, match="binding"):
        sensor.capture(data, frame_identity={}, expected_binding=binding)
    mj.mj_forward(model, data)
    binding = data_binding(data)
    data.xpos[1, 0] += .01
    with pytest.raises(SensorDomainError, match="binding"):
        sensor.capture(data, frame_identity={}, expected_binding=binding)


@pytest.mark.parametrize("change", ["size", "clip", "material"])
def test_source_model_changes_require_new_explicit_sensor(r3, change):
    model, data, sensor, _ = capture(r3)
    if change == "size": model.geom_size[0, 0] += .001
    elif change == "clip": model.vis.map.znear = .01
    else: model.geom_rgba[0, 0] = .2
    with pytest.raises(SensorDomainError, match="changed"):
        sensor.capture(data, frame_identity={}, expected_binding=data_binding(data))


def test_no_blas_old_projection_norm_or_error_policy_is_used(r3, monkeypatch):
    model, data = scene()
    def forbidden(*args, **kwargs):
        raise AssertionError("BLAS/old helper/error policy is forbidden in new sensor")
    for name in ("matmul", "dot", "einsum", "seterr", "errstate"):
        monkeypatch.setattr(np, name, forbidden)
    monkeypatch.setattr(np.linalg, "norm", forbidden)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sensor = LiveWristSensor(model, "target", r3, BoundaryUncertainty(1e-9, 1e-3, "TEST_ONLY"))
        row = sensor.capture(data, frame_identity={}, expected_binding=data_binding(data))
    assert row["center"]["uv_px"] == [160., 120.]


def test_output_provenance_is_snapshot_not_mutable_alias(r3):
    model, data = scene()
    sensor = LiveWristSensor(model, "target", r3, BoundaryUncertainty(1e-9, 1e-3, "TEST_ONLY"))
    frame = {"source": {"frame_index": 7}}
    row = sensor.capture(data, frame_identity=frame, expected_binding=data_binding(data))
    frame["source"]["frame_index"] = 8
    assert row["frame_identity"]["source"]["frame_index"] == 7
    row["R3_helper_provenance"]["schema"] = "wrong"
    assert r3.helper_provenance["schema"] == "owned-CPython-R3-bitcopy-build-v1"


def test_source_has_no_numpy_teacher_import_or_warning_suppression():
    tree = ast.parse((ROOT/"src/so101/live_wrist_sensor.py").read_text())
    assert not any(isinstance(n, ast.MatMult) for n in ast.walk(tree))
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not any(name and (name.startswith("numpy") or "rust_wrist_labels" in name or name == "warnings") for name in imports)


def test_complete_portable_state_wrapper_binds_the_actual_data_used_by_renderer(r3, monkeypatch):
    arm = ''.join(f'<body pos="0 0 .01"><joint name="a{i}"/><geom type="sphere" size=".002"/>' for i in range(6)) + '</body>'*6
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><camera name="wrist_cam" pos="0 0 .1"/>'+arm+
        '<body name="target"><freejoint/><geom type="box" size=".001 .001 .001" group="2"/></body></worldbody></mujoco>')
    data = mj.MjData(model)
    mapping = dict(joint_names=[f'a{i}' for i in range(6)], body_names=['target'], qpos_offsets=[6])
    state = dict(joint_positions_rad=[0.]*6, body_poses_xyz_wxyz=[[0., 0., 0., 1., 0., 0., 0.]])
    sensor = LiveWristSensor(model, 'target', r3, BoundaryUncertainty(1e-9, 1e-3, 'TEST_ONLY'))
    def forbidden(*args, **kwargs):
        raise AssertionError('NEW portable capture must use only explicit FK/position stages')
    for name in ('mj_forward', 'mj_step', 'mj_forwardSkip', 'mj_step1', 'mj_step2',
                 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration', 'mj_fwdConstraint'):
        monkeypatch.setattr(mj, name, forbidden)
    calls = []
    original_kin, original_pos = mj.mj_kinematics, mj.mj_fwdPosition
    def kinematics(*args):
        calls.append('mj_kinematics')
        return original_kin(*args)
    def position(*args):
        calls.append('mj_fwdPosition')
        return original_pos(*args)
    monkeypatch.setattr(mj, 'mj_kinematics', kinematics)
    monkeypatch.setattr(mj, 'mj_fwdPosition', position)
    row = sensor.capture_portable_state(data, state, mapping, frame_identity={'state_id':'actual-source'})
    assert calls == ['mj_kinematics', 'mj_fwdPosition']
    assert row['actual_local_fk_binding'] == data_binding(data)
    assert row['center']['uv_px'] == [160., 120.]
    with pytest.raises(SensorDomainError, match='Complete'):
        sensor.capture_portable_state(data, state, {**mapping, 'body_names':[], 'qpos_offsets':[]}, frame_identity={})


@pytest.mark.parametrize('control_name', ['near_clip_crossing', 'opaque_occlusion', 'target_image_boundary'])
def test_frozen_analytic_adversarial_controls_keep_uncertainty_honest(r3, control_name):
    from so101.live_wrist_controls import controls
    from so101.camera_geometry_audit import GeometryAudit
    from so101.render_repeatability_audit import ReferenceScene
    control = next(row for row in controls() if row['name'] == control_name)
    model = mj.MjModel.from_xml_string(control['xml'])
    data = mj.MjData(model)
    sensor = LiveWristSensor(model, 'target', r3, BoundaryUncertainty(1e-9, 1e-3, 'EXPLICIT_SYNTHETIC_TEST_ONLY'))
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        row = sensor.capture_portable_state(data, control['state'], control['mapping'], frame_identity={'control':control_name})
    assert row['center_frustum_membership'] is control['expected']['center']
    if 'required_flag' in control['expected']:
        assert control['expected']['required_flag'] in row['boundary_uncertainty_flags']
    if 'bbox' in control['expected']:
        assert row['unoccluded_geometry_bbox_xyxy_px'] is control['expected']['bbox']
    assert row['visibility'] == 'unresolved_without_actual_occlusion_or_segmentation_evidence'
    assert control['native_dynamics_used'] is False and row['admitted'] is False
    if control_name == 'opaque_occlusion':
        reference = GeometryAudit(80)
        independent = reference.forward(model, data.qpos)
        scene = ReferenceScene(model, independent, {'key_origin':[-.25, -.3, .65], 'key_half_size':.3}, reference)
        hit = scene.intersect(np.array([0., 0., .1]), np.array([0., 0., -1.]), .02, 1.)
        assert hit['body_id'] == model.body('occluder').id
        assert row['center_frustum_membership'] is True  # Not confused with visibility!
    if control_name == 'near_clip_crossing':
        reference = GeometryAudit(80)
        scene = ReferenceScene(model, reference.forward(model, data.qpos), {'key_origin':[-.25, -.3, .65], 'key_half_size':.3}, reference)
        hit = scene.intersect(np.array([0., 0., .1]), np.array([0., 0., -1.]), .02, 1.)
        assert hit['body_id'] == model.body('target').id
        assert hit['distance_m'] == pytest.approx(.025)


def test_hidden_target_is_rejected_without_visual_twin_mutation(r3):
    model, _ = scene()
    model.geom_group[0] = 3
    before = model.geom_group.tobytes()
    with pytest.raises(SensorDomainError, match="render-hidden"):
        LiveWristSensor(model, "target", r3, BoundaryUncertainty(1e-9, 1e-3, "TEST_ONLY"))
    assert model.geom_group.tobytes() == before
