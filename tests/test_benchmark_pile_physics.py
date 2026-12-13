import json

import mujoco
import numpy as np
import pytest

from so101.benchmark_pile_physics import benchmark, pose_drift
from so101.lego_scene import capture_scene_state


def test_pose_drift_handles_quaternion_sign_and_rotation():
    initial = np.array([[0., 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])
    current = np.array([[.003, .004, 0, -1, 0, 0, 0],
                        [0, 0, 0, np.sqrt(.5), 0, 0, np.sqrt(.5)]])
    translation, rotation = pose_drift(initial, current)
    np.testing.assert_allclose(translation, [.005, 0])
    np.testing.assert_allclose(rotation, [0, np.pi / 2], atol=1e-14)


def test_benchmark_rejects_short_hold(tmp_path):
    with pytest.raises(ValueError, match="at least 10"):
        benchmark(tmp_path / "model.mjb", tmp_path / "state.json", seconds=1)


def test_saved_hold_records_loaded_contacts_and_exact_input_hashes(tmp_path):
    xml = """<mujoco><option timestep=".01"/><worldbody>
    <geom name="table" type="plane" size="1 1 .01"/>
    <body name="piece" pos="0 0 .01"><freejoint/>
    <geom name="sphere" size=".01" mass=".001"/></body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=100)
    state = capture_scene_state(model, data, xml, {"scene_id": "s", "catalog_sha256": "c"},
                                status="settled")
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state))
    model_path = tmp_path / "model.mjb"
    mujoco.mj_saveModel(model, str(model_path))
    result = benchmark(model_path, state_path, sample_seconds=1.,
                       contact_bodies=("piece",))
    assert result["simulated_seconds"] >= 10
    assert len(result["model_sha256"]) == len(result["state_sha256"]) == 64
    contact = result["contact_diagnostics"][0]
    assert contact["geom"] == "sphere"
    assert contact["other_geom"] == "table"
    assert contact["maximum_normal_force_n"] == pytest.approx(.00981, rel=.01)
    assert contact["world_flips_above_1mn"] == 0
