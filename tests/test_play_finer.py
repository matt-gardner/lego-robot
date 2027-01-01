"""The page's planner tries finer grips before it pushes neighbours aside, where a piece is exposed first, and ends tries that are lost."""
from types import SimpleNamespace

import numpy as np
import pytest

from so101 import all_grasps, arm_planner as planner, command_continuation, demo_recorder, grasp_continuation as grasping
from test_play_by_hand import table  # noqa: F401, the fixture


def bar(x, y, length, z=0., height=.01, width=.008):
    """Surface points of a bar along x."""
    a, b, c = np.meshgrid(np.arange(-length / 2, length / 2 + .001, .002), np.linspace(-width / 2, width / 2, 5), np.linspace(0, height, 6))
    return np.c_[a.ravel() + x, b.ravel() + y, c.ravel() + z]


def scene_of(*clouds):
    return SimpleNamespace(clouds=clouds, others=lambda i: np.vstack([c for k, c in enumerate(clouds) if k != i] or [np.zeros((0, 3))]), centre=lambda i: planner.box_centre(clouds[i]))


def test_the_exposed_end_of_a_piece_is_the_more_open_one():
    scene = scene_of(bar(0., 0., .08), bar(-.03, .014, .02), bar(-.03, -.014, .02))
    hemmed, middle, free = all_grasps.openness(scene, 0, np.array([[-.03, 0., .005], [0., 0., .005], [.03, 0., .005]]))
    assert hemmed < .012 and hemmed < middle <= free == pytest.approx(all_grasps.OPEN)


def test_a_piece_above_counts_and_one_below_does_not():
    spot = np.array([[0., 0., .005]])
    above, below = scene_of(bar(0., 0., .03), bar(0., 0., .03, z=.014)), scene_of(bar(0., 0., .03, z=.014), bar(0., 0., .03))
    assert all_grasps.openness(above, 0, spot)[0] < .015
    assert all_grasps.openness(below, 0, spot + [0., 0., .014])[0] == pytest.approx(all_grasps.OPEN)
    assert all_grasps.openness(scene_of(bar(0., 0., .03)), 0, spot)[0] == pytest.approx(all_grasps.OPEN)


def test_exposed_grips_come_first_then_the_least_askew_and_least_leaning(monkeypatch):
    def finer(arm, scene, target, toward, seed, askew):
        return [(0., np.array([x, 0., .005]), np.eye(3), np.eye(3), askew, lean) for x in (-.03, .03) for lean in (.3, 0.)]
    monkeypatch.setattr(all_grasps, 'finer', finer)
    monkeypatch.setattr(all_grasps, 'Pile', lambda scene: SimpleNamespace(beside=lambda target: None))
    monkeypatch.setattr(all_grasps, 'room', lambda arm, options, own, points: np.array([abs(o[4]) < .2 for o in options]))
    scene = scene_of(bar(0., 0., .08), bar(-.03, .014, .02), bar(-.03, -.014, .02))
    arm = SimpleNamespace(ik=lambda *_: np.zeros(5), home=np.zeros(6))
    _, options = all_grasps.exposed_first(arm, scene, 0, np.zeros(7), turns=(0., .1, .3))
    assert [(o[1][0], o[4], o[5]) for o in options] == [(x, askew, lean) for x in (.03, -.03) for askew in (0., .1) for lean in (0., .3)]


def steps_of(table, monkeypatch, works=None):  # noqa: F811
    """What each step of the planner's ladder may do, if every grasp fails but that of step ``works``."""
    seen = []

    def goings(command, begin, **_):
        trial = begin()
        arm = trial.demo.arm
        seen.append((('anywhere, shoving' if arm.other_grasps else 'shove') if arm.shover else 'finer' if arm.other_grasps else 'usual', len(arm.avoid)))
        yield dict(success=len(seen) - 1 == works, why='failed', grasp=[len(seen), 0, 0, 1, 0, 0, 0]), None
    monkeypatch.setattr(command_continuation, 'goings', goings)
    if not table.running:
        table.begin('grasp', 5)
    for _ in table._goings(lambda: False):
        pass
    return seen


def test_finer_grips_come_between_the_usual_ones_and_shoving_and_cost_it_no_try(table, monkeypatch):  # noqa: F811
    from so101.play.table import ANYWHERE, MOST_GRASPS
    seen, anywhere, listed = steps_of(table, monkeypatch), len(ANYWHERE), MOST_GRASPS - 1
    assert [kind for kind, _ in seen] == ['usual', 'finer', 'finer', *['anywhere, shoving'] * (anywhere - 1), *['shove'] * listed, 'finer', *['anywhere, shoving'] * (anywhere - 1)]
    assert [failed for kind, failed in seen if kind in ('usual', 'shove')] == list(range(MOST_GRASPS))  # What the others failed at does not count for the listed ones,
    assert [failed for kind, failed in seen if kind not in ('usual', 'shove')] == [1, *range(2, 2 + anywhere), *range(MOST_GRASPS + 1 + anywhere, MOST_GRASPS + 1 + 2 * anywhere)]  # but they know of every failure.
    assert [kind for kind, _ in steps_of(table, monkeypatch, works=0)] == ['usual']
    assert [kind for kind, _ in steps_of(table, monkeypatch, works=1)] == ['usual', 'finer']


def place_with(rows, parts=3):
    """A place whose recorder gets one of ``rows``, gripper and body poses, at every tick."""
    going, left = object.__new__(command_continuation.Place), iter(rows[1:])
    recorder = SimpleNamespace(observations=[(0., 'lift', None, *rows[0])], touching=set())
    recorder.tick = lambda: recorder.observations.append((0., 'lift', None, *next(left)))
    going.arm, going.recorder, going.seen, going.demo = SimpleNamespace(lessons=False), recorder, 1, SimpleNamespace(target=0, scene=SimpleNamespace(parts=[None] * parts))
    return going


def test_a_place_ends_as_soon_as_another_piece_has_come_along_too_far():
    hand = np.tile([0., 0., 0., 1., 0., 0., 0.], (6, 1))
    rows = []
    for k in range(60):  # Hand, piece and a second one rise together by 2 mm a frame; the third stays.
        up = np.array([0., 0., .002 * k, 0., 0., 0., 0.])
        bodies = np.array([[.01, 0, 0, 1, 0, 0, 0], [.02, 0, 0, 1, 0, 0, 0], [.05, 0, 0, 1, 0, 0, 0]], float)
        rows.append((hand + up, bodies + up * [[1.], [1.], [0.]]))
    going = place_with(rows)
    going.watch_company()
    going.watch_company()  # Asked for twice, it counts once.
    with pytest.raises(demo_recorder.Failed, match='came along'):
        for _ in rows[1:]:
            going.recorder.tick()
    seen = going.recorder.observations
    along = lambda rows: np.delete(planner.carried_along([r[3][4] for r in rows], [r[4] for r in rows], 0), 0).max()
    assert along(seen) > planner.CARRIED_ALONG >= along(seen[:-1])  # Not a frame too early, and the end would have said the same.


def test_a_place_goes_on_while_the_others_stay():
    hand, bodies = np.tile([0., 0., 0., 1., 0., 0., 0.], (6, 1)), np.array([[.01, 0, 0, 1, 0, 0, 0], [.05, 0, 0, 1, 0, 0, 0]], float)
    rows = [(hand + [0, 0, .002 * k, 0, 0, 0, 0], bodies + np.outer([1., 0.], [0, 0, .002 * k, 0, 0, 0, 0])) for k in range(60)]
    going = place_with(rows, 2)
    going.watch_company()
    for _ in rows[1:]:
        going.recorder.tick()


def test_a_dropped_piece_is_one_out_of_the_jaws():
    going = object.__new__(command_continuation.Place)
    at = np.array([.01, 0., 0.])
    going.demo, going.recorder = SimpleNamespace(in_hand=lambda: at + [0., 0., .05]), SimpleNamespace(touching=set())
    assert going.lost(at) and not going.lost(at + [0., 0., .04])
    going.recorder.touching = {4}
    assert not going.lost(at)


def test_a_joint_held_up_ends_the_try_when_the_end_would_refuse_it():
    lag, limit = iter([.5, .9, 1.1]), np.radians(demo_recorder.BEHIND_DEG)
    recorder = SimpleNamespace(applied=[], q=[np.zeros(6)])

    def tick():
        recorder.applied.append(np.r_[next(lag) * limit, np.zeros(5)])
        recorder.q.append(np.zeros(6))
    recorder.tick = tick
    going = object.__new__(grasping.Continuation)
    going.recorder = recorder
    going.watch_joints()
    recorder.tick()
    recorder.tick()
    assert demo_recorder.Recorder.behind(recorder) < demo_recorder.BEHIND_DEG
    with pytest.raises(demo_recorder.Failed, match='did not follow'):
        recorder.tick()
    assert demo_recorder.Recorder.behind(recorder) > demo_recorder.BEHIND_DEG
