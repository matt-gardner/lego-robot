"""The wrist camera check runs in a short-lived copy of the process. A copy that gets killed is no reason to lose an episode."""
import os
import signal

import pytest

pytest.importorskip('scipy')
from so101 import arm_planner as planner


class View:
    """Stands for ``WristView``; kills its own process as long as there are marks left."""

    marks = None

    def __init__(self, arm, scene):
        pass

    def fewest_pixels(self, shots, target):
        left = sorted(self.marks.iterdir())
        if left:
            left[0].unlink()
            os.kill(os.getpid(), signal.SIGKILL)
        return 123


@pytest.fixture
def aside(monkeypatch, tmp_path):
    View.marks = tmp_path
    monkeypatch.setattr(planner, 'WristView', View)
    monkeypatch.setattr(planner.time, 'sleep', lambda _: None)
    return planner.WristViewAside(None, None)


def test_a_killed_camera_check_is_made_again(aside, tmp_path):
    for name in 'ab':
        (tmp_path / name).touch()
    assert aside.fewest_pixels([], 0) == 123


def test_a_camera_check_that_keeps_dying_is_an_error(aside, tmp_path):
    for name in 'abcdef':
        (tmp_path / name).touch()
    with pytest.raises(RuntimeError, match='own process'):
        aside.fewest_pixels([], 0)
    assert len(list(tmp_path.iterdir())) == 2
