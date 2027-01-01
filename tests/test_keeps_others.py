"""flowing.KeepsOthers: a grasp is given up before the jaws move if any piece was pushed away, and only then."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import flowing
from so101.demo_recorder import Failed


def going(moved_mm, body):
    before = np.zeros((3, 7))
    now = before.copy()
    now[body, 0] = moved_mm / 1e3
    some = flowing.KeepsOthers.__new__(flowing.KeepsOthers)
    some.demo, some.seen = SimpleNamespace(target=1, world=SimpleNamespace(poses=lambda: now)), 1
    some.recorder = SimpleNamespace(observations=[(None, None, None, None, before)])
    return some


@pytest.mark.parametrize('body', [0, 1, 2])  # Body 1 is the told piece.
def test_goes_on(body):
    going(2.9, body).before_closing()


@pytest.mark.parametrize('body, why', [(0, 'moves another'), (1, 'pushes the piece'), (2, 'moves another')])
def test_gives_up(body, why):
    with pytest.raises(Failed, match=why):
        going(3.1, body).before_closing()
