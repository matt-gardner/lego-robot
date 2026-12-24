"""When a planner takes over from a policy, and what training may learn from the result."""
import numpy as np
import pytest

pytest.importorskip('scipy')
from lego_data_fixture import lego_data  # noqa: F401
from so101 import recovery
from so101.sft_view import continuous_ranges, starts
from so101.trajectory_data import load_trajectory, policy_rows

TIME = np.arange(300) / 30
STILL = np.zeros((300, 3))


def test_the_planner_takes_over_when_the_hand_stops_coming_closer_and_once_at_random_before():
    gaps = np.maximum(.03, .3 - .1 * TIME)  # Arrives 30 mm away after 2.7 s and stays there.
    (stall, kind), (early, other) = recovery.handovers(gaps, STILL, TIME, 15, np.random.default_rng(0))
    assert (kind, other) == ('stall', 'random')
    assert TIME[stall] == pytest.approx(3.7, abs=.1)
    assert TIME[15] + 1 <= TIME[early] < TIME[stall]


def test_moving_the_piece_hands_over_at_once():
    pieces = STILL.copy()
    pieces[90:] = [.002, 0, 0]
    assert recovery.handovers(np.maximum(.03, .3 - .1 * TIME), pieces, TIME, 15, np.random.default_rng(0))[0] == (90, 'touch')


def test_a_rollout_that_stays_far_away_gives_only_a_random_moment_and_a_short_one_gives_none():
    far = .4 - .02 * np.minimum(TIME, 5)
    moments = recovery.handovers(far, STILL, TIME, 15, np.random.default_rng(0))
    assert [kind for _, kind in moments] == ['random'] and TIME[moments[0][0]] <= 5
    assert recovery.handovers(far[:40], STILL, TIME[:40], 15, np.random.default_rng(0)) == []


def test_motion_under_way_dies_out_smoothly(monkeypatch):
    monkeypatch.setattr(recovery.Recorder, 'tick', lambda self: self.requested.append(self.request.copy()))
    recorder = object.__new__(recovery.CoastingRecorder)
    recorder.request, recorder.requested = np.zeros(6), []
    recorder.tick()
    assert not recorder.requested[-1].any()
    speed = np.array([.8, -.4, 0, 0, 0, 0])
    recorder.world = type('World', (), dict(joint_velocities=lambda self: speed, joints=lambda self: np.zeros(6)))()
    recorder.coast()
    for _ in range(400):
        recorder.tick()
    path = np.asarray(recorder.requested)
    np.testing.assert_allclose((path[1] - path[0]) / recovery.DT, speed, rtol=.05)
    assert np.abs(np.diff(path, n=2, axis=0)[1:]).max() / recovery.DT ** 2 < 6.1 * .8 / recovery.COAST_S
    assert np.abs(path).max() < .06 and not path[-100:].any() and not recorder.request.any()

    stuck = np.array([0, .1, 0, 0, 0, 0])  # Targets pressing on past where the arm can go.
    recorder.world = type('World', (), dict(joint_velocities=lambda self: np.zeros(6), joints=lambda self: np.zeros(6)))()
    recorder.request, recorder.requested = stuck, [stuck]
    recorder.coast()
    assert not recorder.request.any()  # Planned motion starts where the arm really is.
    for _ in range(400):
        recorder.tick()
    path = np.asarray(recorder.requested)[:, 1]
    assert np.all(np.diff(path) <= 0) and np.abs(np.diff(path)).max() / recovery.DT < .4 and path[1] > .0999 and path[-1] == 0


def test_a_way_in_that_jerks_is_replaced_by_the_first_smooth_one(monkeypatch):
    jerks = dict(straight=113., raised=40., opened=5., later=1.)
    demo = object.__new__(recovery.Recovery)
    demo.arm = demo.scene = demo.target = None
    demo.command, demo.world = 'push', type('World', (), dict(joints=lambda self: np.zeros(6)))()
    demo.plan = dict(route='straight', above=np.zeros(6))
    monkeypatch.setattr(recovery.Recovery, 'rehearse', lambda self, above, seconds, route: jerks[route])
    monkeypatch.setattr(recovery.planner, 'ways_in', lambda *_: iter(('straight', 'raised', 'opened', 'later')))
    demo.choose_way()
    assert demo.plan['route'] == 'opened'
    jerks.update(opened=50., later=16.)
    with pytest.raises(recovery.Refused, match='smooth'):
        demo.choose_way()


@pytest.mark.parametrize('phrase', ['grasp', 'push', 'place'])
def test_no_label_comes_from_before_the_handover(lego_data, phrase):
    saved = load_trajectory(lego_data.recording('a', frames=200, phrase=phrase, prefix_ticks=600, prefix_sha256='0' * 64, takeover=dict(kind='stall', tick=600)))
    labelled = [rows[i]['tick'] for low, high in continuous_ranges(saved) for rows in [policy_rows(saved, low, high)] for i in starts(rows)]
    assert min(labelled) == 600
    plain = load_trajectory(lego_data.recording('b', frames=200, phrase='grasp', prefix_ticks=600, prefix_sha256='0' * 64))
    assert continuous_ranges(plain)[0][0] == 0  # Older recordings with a prefix of their own keep it.
