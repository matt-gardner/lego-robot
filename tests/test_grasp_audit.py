"""Recorded grasps that were wrongly called successes fail the check of saved poses, and good ones pass."""
from pathlib import Path

import pytest

from so101.demo_recorder import saved_grasp_held
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/dockyard/lego-robot-data/data/trajectories')
LOST = ('pile_0821/traj_da13e0c898bf2d9afbad', 'pile_0135/traj_56c1753c48b7b2bd6eea', 'pile_0372/traj_8150fcd07707113be9b9',
        'pile_1093/traj_2c47f3e816433b75a399', 'pile_0898/traj_abca707df94c6a9b5b48', 'pile_0042/traj_d2b444ce30c93cfb1cf5')
HELD = ('pile_1776/traj_78f1ad80045c2ad06aed', 'pile_0924/traj_32da46e0eac5ad7a38ee', 'pile_1495/traj_73a678db4a2fdf634922',
        'pile_1548/traj_0a6252eb5caaaaed087b', 'pile_1093/traj_20d46a0f728d1229752b')  # The last two shifted most and rose least.


@pytest.mark.parametrize('name, held', [(name, False) for name in LOST] + [(name, True) for name in HELD])
def test_a_grasp_only_counts_if_the_hand_carried_the_target(name, held):
    if not (DATA / name).is_dir():
        pytest.skip('recordings are not mounted')
    assert saved_grasp_held(load_trajectory(DATA / name))[0] == held
