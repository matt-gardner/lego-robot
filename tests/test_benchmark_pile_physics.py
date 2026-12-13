import numpy as np
import pytest

from so101.benchmark_pile_physics import benchmark, pose_drift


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
