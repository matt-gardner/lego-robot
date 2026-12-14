import math

import mujoco as mj
import numpy as np
import pytest

from so101.camera_geometry_audit import GeometryAudit, Pose


@pytest.fixture
def reference():
    pytest.importorskip("mpmath")
    return GeometryAudit(80)


def as_float(values):
    return np.array([float(x) for x in values])


def test_analytic_offset_hinge_camera_and_nonzero_reference(reference):
    model = mj.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><worldbody>
      <body pos="1 0 0"><joint type="hinge" axis="0 0 1" pos=".1 0 0" ref=".3"/>
      <geom type="box" size=".1 .1 .1"/><camera name="wrist_cam" pos=".1 0 .2"/>
      </body></worldbody></mujoco>''')
    result = reference.forward(model, [.3 + math.pi/2])
    np.testing.assert_allclose(as_float(result["bodies"][1].position), [1.1, -.1, 0], atol=2e-16, rtol=0)
    np.testing.assert_allclose(as_float(result["cameras"][0].position), [1.1, 0, .2], atol=2e-16, rtol=0)


@pytest.mark.parametrize("joint_xml,qpos", [
    ('<joint type="hinge" axis="0 1 0" pos=".01 -.02 .03"/>', [.81]),
    ('<joint type="slide" axis="1 2 3"/>', [.12]),
    ('<joint type="ball" pos=".01 -.02 .03"/>', [.91, .21, -.13, .32]),
    ('<freejoint/>', [.2, -.4, .3, .91, .21, -.13, .32]),
])
def test_independent_chain_matches_actual_local_fk_geometry(reference, joint_xml, qpos):
    model = mj.MjModel.from_xml_string(f'''<mujoco><worldbody><body pos=".13 .17 .2" quat=".9 .1 .2 .3">
      {joint_xml}<geom type="box" size=".03 .02 .01" pos=".01 .02 -.03" quat=".9 .2 .1 -.1"/>
      <camera name="wrist_cam" pos=".02 -.04 .08" quat=".8 -.2 .1 .3"/>
      <body pos=".1 -.2 .1"><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".02"/></body>
      </body></worldbody></mujoco>''')
    data = mj.MjData(model)
    data.qpos[:] = qpos + [.07]
    result = reference.forward(model, data.qpos.copy())
    mj.mj_fwdPosition(model, data)
    for key, actual in (("bodies", data.xpos), ("geoms", data.geom_xpos), ("cameras", data.cam_xpos)):
        for pose, value in zip(result[key], actual, strict=True):
            np.testing.assert_allclose(as_float(pose.position), value, atol=1e-14, rtol=0)
    for key, actual in (("bodies", data.xmat), ("geoms", data.geom_xmat), ("cameras", data.cam_xmat)):
        for pose, value in zip(result[key], actual, strict=True):
            metrics = reference.matrix_metrics(pose, value.reshape(3, 3))
            assert metrics["rotation_angle_rad"] < 1e-14
            assert metrics["rotation_entry_max_abs"] < 1e-14


def test_camera_handedness_and_pinhole_are_independent_analytic_values(reference):
    camera = Pose(reference.numbers([0, 0, 0]), reference.numbers([1, 0, 0, 0]))
    actual = reference.project(camera, reference.numbers([1, 1, -2]), fovy_deg=90)
    np.testing.assert_allclose(as_float(actual), [220, 60, 2], atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="in front"):
        reference.project(camera, reference.numbers([0, 0, 1]), fovy_deg=90)
    with pytest.raises(ValueError, match="intrinsics"):
        reference.project(camera, reference.numbers([0, 0, -1]), fovy_deg=180)


def test_reference_does_not_change_global_precision_or_use_runtime_fk(monkeypatch, reference):
    import mpmath
    precision = mpmath.mp.dps
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/><camera name="wrist_cam"/></worldbody></mujoco>')
    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime FK/BLAS is not a reference operand")
    for name in ("mj_kinematics", "mj_fwdPosition", "mj_forward", "mj_step", "mju_mulQuat", "mju_quat2Mat"):
        monkeypatch.setattr(mj, name, forbidden)
    for name in ("matmul", "dot", "einsum"):
        monkeypatch.setattr(np, name, forbidden)
    assert len(reference.forward(model, [])["cameras"]) == 1
    assert mpmath.mp.dps == precision


def test_relative_orientation_sign_and_pi_are_stable(reference):
    identity = Pose(reference.numbers([0, 0, 0]), reference.numbers([1, 0, 0, 0]))
    assert reference.relative_angle(identity, [-1, 0, 0, 0]) == 0
    assert float(reference.relative_angle(identity, [0, 1, 0, 0])) == pytest.approx(math.pi)
    metrics = reference.matrix_metrics(identity, [[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    assert metrics["rotation_angle_rad"] == pytest.approx(math.pi)


def test_unsupported_and_invalid_inputs_fail_closed(reference):
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><body mocap="true"><geom size=".1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="mocap"):
        reference.forward(model, [])
    with pytest.raises(ValueError, match="Nonfinite"):
        reference.numbers([float("nan")])
    with pytest.raises(ValueError, match="Zero"):
        reference.unit(reference.numbers([0, 0, 0, 0]))


def test_wrong_local_geometry_negative_control_is_detected(reference):
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><body pos=".1 .2 .3"><geom size=".1"/><camera name="wrist_cam"/></body></worldbody></mujoco>')
    original = reference.forward(model, [])["cameras"][0]
    model.body_pos[1, 0] += .01
    wrong = reference.forward(model, [])["cameras"][0]
    assert float(reference.norm(tuple(a-b for a, b in zip(original.position, wrong.position)))) > .009
