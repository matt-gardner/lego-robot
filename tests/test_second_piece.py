"""second_piece.set_down_too tells a piece that arrives at the goal with the told one from one that falls off or stays."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import second_piece


@pytest.mark.parametrize('falls_at, found', [(None, [1]), (30, [])])
def test_only_what_arrives_with_the_told_piece(falls_at, found):
    time = np.arange(61) / 30
    poses = np.zeros((61, 3, 7))
    poses[:, 0, 0] = np.linspace(0, .3, 61)
    poses[:, 0, 2] = .1 * np.sin(np.linspace(0, np.pi, 61)) + .01
    poses[:, 1] = poses[:, 0] + [0, 0, .01, 0, 0, 0, 0]
    if falls_at:
        poses[falls_at + 1:, 1, :3] = [.15, 0, .01]
    assert second_piece.set_down_too(dict(time_s=time, body_poses_xyz_wxyz=poses), 0, 0) == found
