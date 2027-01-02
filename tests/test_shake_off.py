"""The page's planner tips off what rides on a piece that it lifted, and aims again where a piece topples beside its goal."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from so101 import arm_planner as planner, command_continuation, demo_recorder, shake_off
from test_play_by_hand import HOME, INDEX, table  # noqa: F401, the fixture

FLAT = [1., 0., 0., 0.]


def slab(x, y, z):
    a, b, c = np.meshgrid(*(np.linspace(-size / 2, size / 2, max(2, round(size / .002) + 1)) for size in (x, y, z)), indexing='ij')
    return np.c_[a.ravel(), b.ravel(), c.ravel()]


def test_only_what_came_up_and_touches_the_piece_rides_on_it():
    clouds = [slab(.06, .03, .004), *[slab(.008, .008, .004)] * 3]
    start = np.array([[0, 0, .01, *FLAT], [.02, 0, .0142, *FLAT], [0, 0, .0058, *FLAT], [.2, 0, .01, *FLAT]])
    now = start + [0, 0, .02, 0, 0, 0, 0] * np.array([[1], [1], [0], [1]])  # The one below stays behind, the last was lifted elsewhere.
    assert shake_off.riding(clouds, now, start, 0) == [1]


def test_the_seat_is_the_side_on_which_they_lie():
    turned = [np.cos(.5), np.sin(.5), 0., 0.]
    pose = np.array([.1, .1, .1, *turned])
    points, up = shake_off.at(slab(.06, .03, .004), pose), planner.rotation(turned) @ [0., 0., 1.]
    assert shake_off.seat(pose, points, np.array([pose[:3] + .005 * up])) == pytest.approx(up)
    assert shake_off.seat(pose, points, np.array([pose[:3] - .005 * up])) == pytest.approx(-up)


def test_a_piece_that_lies_beside_its_goal_is_let_go_on_the_other_side():
    def asked(lessons=False, area=None, **changes):
        report = dict(success=False, goal_error_mm=20., height_mm=0., rest_motion_mm=0., carried_along_mm=0.) | changes
        going = SimpleNamespace(arm=SimpleNamespace(lessons=lessons), aim=[.2, .05], trial=SimpleNamespace(goal=[.2, .05]), recorder=SimpleNamespace(phase='rest', touching=set()),
                                demo=SimpleNamespace(area=area, resting_centre=lambda: np.array([.22, .05, 0.])))
        return command_continuation.missed(going, report)
    assert asked() == pytest.approx([.18, .05])
    for other in (dict(lessons=True), dict(area=[0, 0, .05]), dict(success=True), dict(goal_error_mm=90.), dict(height_mm=5.), dict(carried_along_mm=90.)):
        assert asked(**other) is None


def test_a_tile_that_lies_on_a_brick_falls_off_before_the_brick_is_carried_away(table, monkeypatch):  # noqa: F811
    from so101.play.piles import Piles
    record = Piles(HOME / 'data', INDEX).record('pile_1322')
    brick, tile = (record['raw'][record['parts'][i]] for i in (14, 2))
    low = [planner.surface_points(part)[:, 2].min() for part in (brick, tile)]
    top = planner.surface_points(brick)[:, 2].max()
    at = np.array([.2, -.1, planner.TABLE_Z - low[0]])
    table.load(dict(parts=[brick, tile], poses=[[*at, *FLAT], [*at[:2], at[2] + top - low[1] + .0002, *FLAT]], walls=[]))
    came, tried = [], shake_off.tried
    monkeypatch.setattr(shake_off, 'tried', lambda *args: came.append(tried(*args)) or came[-1])
    table.begin('place', 0, [.2, .12])
    told = dict(done=False)
    while not told['done']:
        told = table.plan()
    assert told['found'] and came and came[-1][0] is not None
    state = table.follow()
    while state['running']:
        state = table.follow()
    assert state['ended']['success'], json.dumps(state['ended'])
    bodies = np.array(state['bodies'])
    assert state['ended']['measured']['carried_along_mm'] < planner.CARRIED_ALONG * 1e3 - 1
    assert np.linalg.norm(bodies[1, :2] - at[:2]) < .1 < np.linalg.norm(bodies[1, :2] - bodies[0, :2])


def test_finger_grids_are_kept_by_shape_and_only_two_of_them():
    from so101 import finger_room
    made, grids = [], []
    make = lambda arm: made.append(arm) or len(made)
    usual, bold, bolder = object(), object(), object()
    ask = lambda shapes: finger_room.grid_of(SimpleNamespace(shapes=shapes), grids, make)
    assert [ask(shapes) for shapes in (usual, bold, usual, bold)] == [1, 2, 1, 2]  # Other arms, the same shapes.
    assert ask(bolder) == 3 and len(grids) == finger_room.KEPT == 2
    assert ask(bold) == 2 and ask(usual) == 4
