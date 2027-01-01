"""stand_mass.sight_set looks for more only when it must; side_scenes.right_grasp asks the usual grasps before it lists the finer ones."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import side_scenes as side
import stand_mass


def sought(monkeypatch, options, lines, stands=lambda at: True, outward=False):
    """What ``sight_set`` returns, and the (grasp, lean number) asked. ``options``: numbers of the grasps, None where the hand does not fit. ``lines``: which of those asked are lines."""
    asked, leans = [], list(range(20))
    monkeypatch.setattr(stand_mass, 'LEANS', leans)
    monkeypatch.setattr(stand_mass.grasping, 'fit', lambda arm, obstacles, option, seed: None if option is None else dict(at=np.full(5, float(option)), opened=0.))
    monkeypatch.setattr(stand_mass, 'stands', lambda arm, obstacles, q: stands(q[0]))
    monkeypatch.setattr(stand_mass, 'same_grasp', lambda arm, one, other: one['at'][0] == other['at'][0])

    def line(arm, scene, target, obstacles, grasp, rng, lean, turn, least):
        asked.append((grasp['at'][0], round(np.degrees(lean))))
        return 'line' if (grasp['at'][0], len([a for a in asked if a[0] == grasp['at'][0]])) in lines else None
    monkeypatch.setattr(stand_mass, 'line_of_sight', line)
    drawn = SimpleNamespace(permutation=np.array, random=lambda: 1.)
    return stand_mass.sight_set(None, None, 0, None, options, None, drawn, 0., 3, outward), asked


def test_the_first_grasp_and_lean_are_enough_if_they_do(monkeypatch):
    assert sought(monkeypatch, [None, 1, 2], {(1, 1)}) == ('line', [(1, 0)])


def test_all_leans_of_a_grasp_come_before_the_next_and_none_twice(monkeypatch):
    found, asked = sought(monkeypatch, [1, 1, 2], {(2, 1)})
    assert found == 'line' and asked == [(1, lean) for lean in range(stand_mass.LEANS_TRIED)] + [(2, 0)]


def test_leans_count_from_the_grasps_own_far_away(monkeypatch):
    monkeypatch.setattr(stand_mass, 'lean_of', lambda arm, q: np.radians(-20))
    _, asked = sought(monkeypatch, [1], set(), outward=True)
    assert asked == [(1, lean - 20) for lean in range(stand_mass.LEANS_TRIED)]


def test_hands_are_drawn_in_order_and_all_if_few():
    rows = [(.05, 1.), (.04, 2.), (.03, 3.)]
    some = stand_mass.drawn_hands(np.random.default_rng(1), rows, 2)
    assert len(some) == 2 and some == [row for row in rows if row in some]
    assert stand_mass.drawn_hands(np.random.default_rng(1), rows[:1], 2) == rows[:1] and stand_mass.drawn_hands(np.random.default_rng(1), [], 2) == []


def test_it_ends_after_so_many_grasps(monkeypatch):
    found, asked = sought(monkeypatch, range(1, 9), set())
    assert found.startswith('no line') and {grasp for grasp, _ in asked} == set(range(1, stand_mass.GRASPS + 1))


@pytest.mark.parametrize('options, why', [([None], 'no grasp fits'), ([None, 1], 'no hand can stand at a grasp')])
def test_why_not(monkeypatch, options, why):
    assert sought(monkeypatch, options, set(), stands=lambda at: False) == (why, [])


@pytest.mark.parametrize('fits, listed', [(1, [False]), (3, [False, True]), (None, [False, True])])
def test_finer_grasps_are_listed_only_if_no_usual_one_fits(monkeypatch, fits, listed):
    asked, tried = [], []
    monkeypatch.setattr(side.grasping, 'Obstacles', lambda scene, target: None)

    def nearest(arm, scene, target, toward, joints, finer):
        asked.append(finer)
        return [0, 1, 2, 3, 4] if finer else [0, 1]

    def fit(arm, obstacles, option, joints):
        tried.append(option)
        return 'found' if option == fits else None
    monkeypatch.setattr(side.grasping, 'nearest_grasps', nearest)
    monkeypatch.setattr(side.grasping, 'fit', fit)
    assert side.right_grasp(SimpleNamespace(site=lambda q: q), None, 0, None)[0] == (None if fits is None else 'found')
    assert asked == listed and tried == list(range(5 if fits is None else fits + 1))
