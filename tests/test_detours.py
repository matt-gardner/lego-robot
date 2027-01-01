"""flowing.detours: a grasp given up because something was pushed is tried by other ways, smallest first, and only as long as the way is at fault."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import flowing

MOVES, FAILS = flowing.PUSHED[0], 'piece was not picked up'


def tried(monkeypatch, ends, plans):
    """What is asked, where ``ends(at, rise, over)`` says how a detour ends: None if it works."""
    asked = []
    monkeypatch.setattr(flowing, 'detour', lambda going, plan, rise, over: None if ends(plan['at'][0], rise, over) == 'no way' else dict(plan, rise=rise, over=over))

    def run(kind, plan):
        why = ends(plan['at'][0], plan['rise'], plan['over'])
        asked.append((plan['at'][0], plan['rise'], plan['over']))
        return dict(kind=kind, success=why is None, why=why)
    reports = [report for report, _ in flowing.detours(lambda: None, None, False, lambda *_: SimpleNamespace(run=run), plans)]
    return asked, reports


def plan(at, **more):
    return dict(at=np.full(5, float(at)), bend=0.) | more


def test_the_smallest_that_works_is_the_last(monkeypatch):
    asked, reports = tried(monkeypatch, lambda at, rise, over: None if over >= .02 else MOVES, [plan(1), plan(2)])
    assert asked == [(1., 0., .05), (1., 0., .005), (1., 0., .01), (1., 0., .02)]
    assert [report['success'] for report in reports] == [False, False, True]


def test_where_only_the_highest_works_it_is_the_answer(monkeypatch):
    _, reports = tried(monkeypatch, lambda at, rise, over: None if over == .05 else MOVES, [plan(1)])
    assert [report['success'] for report in reports] == [False] * (len(flowing.DETOURS) - 1) + [True]


def test_a_grasp_without_room_costs_one_try_and_none_is_asked_twice(monkeypatch):
    asked, _ = tried(monkeypatch, lambda at, rise, over: FAILS if at == 1 else MOVES, [plan(1), plan(1), plan(2)])
    assert asked == [(1., 0., .05), (2., 0., .05)]


@pytest.mark.parametrize('more, smallest', [(dict(bend=.02), .03), (dict(bend=.02, first_part=100), .005)])
def test_no_height_again_except_of_the_way_of_recordings_which_is_another(monkeypatch, more, smallest):
    asked, _ = tried(monkeypatch, lambda *_: None, [plan(1, **more)])
    assert asked == [(1., 0., .05), (1., 0., smallest)]


def test_ways_the_arm_cannot_go_are_passed_over(monkeypatch):
    asked, _ = tried(monkeypatch, lambda at, rise, over: 'no way' if over in (.05, .005) else None, [plan(1)])
    assert asked == [(1., 0., .03), (1., 0., .01)]
