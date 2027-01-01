"""``Arm.lessons``: on for everything a policy may learn from, off for the play page, which only wants the piece moved."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('scipy')

from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.play import table as tables


def standing(lessons):
    """Seconds that a demonstration stands still, and leaves of a motion for the next one, where each could do either."""
    held = []
    demo = object.__new__(demo_recorder.Demonstration)
    demo.arm, demo.recorder = SimpleNamespace(lessons=lessons), SimpleNamespace(hold=held.append)
    demo.stand(.3)
    demo.stand(.3, .15)
    return held, demo.run_on(.3)


def test_hands_stand_between_motions_only_where_no_policy_learns_from_it():
    assert standing(True) == ([0., .15], .3)
    assert standing(False) == ([.3, .3], 0.)


def test_the_page_turns_it_off_for_its_own_arm_only():
    arm = object.__new__(planner.Arm)
    arm.robot = SimpleNamespace(doc=dict(description=dict(fixed=[])))
    page = tables.on_wide_table(arm)
    assert arm.lessons and not page.lessons


def test_only_lessons_turn_to_the_shorter_twin_and_start_gently():
    going, plan = object.__new__(grasping.Continuation), dict(at=np.full(5, 3.))
    going.arm = SimpleNamespace(lessons=False)
    assert going.shorter_twin(plan, [], (), None) is plan and 'twin' not in plan
    asked = []

    def make(longer):
        asked.append(longer)
        return np.full((100, 6), 9.)  # Far from the start, however long it takes.
    grasping.gentle(make, np.zeros(6), lessons=False)
    assert asked == [1.]
    grasping.gentle(make, np.zeros(6))
    assert len(asked) > 2


@pytest.mark.parametrize('near', (True, False))
def test_a_nearly_equal_twin_is_taken_only_where_that_is_wanted(near):
    turn = lambda degrees: planner.rotation([np.cos(np.radians(degrees) / 2), 0., 0., np.sin(np.radians(degrees) / 2)])
    going, site = object.__new__(grasping.Continuation), np.array([.2, 0., .02])
    going.arm = SimpleNamespace(lessons=True, near_twins=near, avoid=())
    going.recorder = SimpleNamespace(request=np.zeros(6))
    going.trial = SimpleNamespace(limits=np.radians([[-180., 180.]] * 6))
    plan = lambda option, wrist: dict(at=np.r_[np.zeros(4), np.radians(wrist)], pose=np.r_[option[1], grasping.quaternion(option[2])])
    first, askew = (0., site, turn(0)), (0., site, turn(160))  # Twenty degrees from being the very twin.
    found = going.shorter_twin(plan(first, 120.), [first, askew], (), lambda option: plan(option, -40.))
    assert found['twin']['wrist_deg'] == (-40. if near else 120.)
