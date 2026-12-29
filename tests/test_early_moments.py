"""Decisions before the first touch: own_attempts.early."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import own_attempts


class Arm:
    def site(self, joints):
        return np.array([joints[0], 0., joints[2], 0., 0., 0.])


def case(heights, touches, ticks, side=None):
    joints = np.zeros((len(heights), 6))
    joints[:, 2] = heights
    if side is not None:
        joints[:, 0] = side
    return Arm(), dict(outcome=dict(touches=dict(rows=touches), late_start=dict(tick=0))), joints, ticks


def test_last_decision_well_above_the_touch():
    heights = np.maximum(.04 - np.arange(2000) * .00004, 0.)  # 4 cm down in 1000 ticks, 10 mm in 250.
    arm, line, joints, ticks = case(heights, [[0, []], [990, [[4, 7]]]], list(range(0, 2000, 250)))
    assert own_attempts.early(arm, line, joints, ticks, [6]) == [3, 1]  # 750 is 9.6 mm over the touch; 1000 touches already.


def test_too_close_to_the_touch_goes_one_back():
    heights = np.maximum(.04 - np.arange(2000) * .00004, 0.)
    arm, line, joints, ticks = case(heights, [[0, []], [800, [[4, 7]]]], list(range(0, 2000, 250)))
    assert own_attempts.early(arm, line, joints, ticks, [6])[0] == 2  # 750 is only 2 mm over it.


def test_taught_ones_and_repeats_are_left_out():
    heights = np.maximum(.04 - np.arange(2000) * .00004, 0.)
    arm, line, joints, ticks = case(heights, [[0, []], [990, [[4, 7]]]], list(range(0, 2000, 250)))
    assert own_attempts.early(arm, line, joints, ticks, [5, 6, 7]) == [3, 1]
    assert own_attempts.early(arm, line, joints, ticks, [6], taught=[3]) == [1]
    assert own_attempts.early(arm, line, joints, ticks, [6], taught=[2]) == []


def test_a_hand_that_stood_still_gives_one():
    heights = np.r_[np.full(800, .01), np.linspace(.01, 0., 190), np.zeros(1010)]
    arm, line, joints, ticks = case(heights, [[0, []], [990, [[4, 7]]]], list(range(0, 2000, 250)))
    assert own_attempts.early(arm, line, joints, ticks, [6]) == [3]
