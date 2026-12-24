"""Going on with a grasp from the middle of another hand's motion, with the real robot model and engine."""
import importlib.util
import math

import numpy as np
import pytest

pytest.importorskip('scipy')

from recorder_checks import FLAT, REST, ROBOT, WHEELS, block
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT

BRICK = block('brick', .016, .008, .0096)


def test_the_smooth_way_keeps_the_first_speed_passes_every_point_and_stops():
    points, speed = np.array([[0., 1.], [.3, .8], [.4, 1.1]]), np.array([.2, -.1])
    way = np.vstack([points[:1], continuation.smooth_way(points, speed, (.6, .4))])
    assert len(way) == 501
    np.testing.assert_allclose(way[[300, 500]], points[1:], atol=1e-12)
    pace = np.diff(way, axis=0) / DT
    np.testing.assert_allclose(pace[0], speed, atol=.01)
    np.testing.assert_allclose(pace[-1], 0, atol=.01)
    assert np.abs(np.diff(pace, axis=0)).max() < .03  # No jump in speed anywhere, the middle point included.
    assert pace[299:301, 0].min() > .1 and np.abs(pace[299:301, 1]).max() < .01  # The second joint turns round there.


def test_far_legs_take_as_long_as_in_recordings_and_short_ones_less():
    assert continuation.leg_seconds(1.9, .3, False) == 2.5 and continuation.leg_seconds(.5, .05, True) == 1.5
    assert continuation.leg_seconds(.05, .005, True) < .6 and continuation.leg_seconds(0., 0., True) == continuation.LEAST_S
    assert continuation.leg_seconds(1.9, .3, True) == 2.5


def test_attitudes_compare_without_regard_to_sign():
    turn = planner.rotation([math.cos(.2), 0., math.sin(.2), 0.])
    q = continuation.quaternion(turn)
    np.testing.assert_allclose(planner.rotation(q), turn, atol=1e-12)
    assert continuation.turn_between(q, -q) < 1e-6
    np.testing.assert_allclose(continuation.turn_between(q, FLAT), .4)


@pytest.fixture(scope='module')
def arm():
    if not ROBOT.exists() or importlib.util.find_spec('legophys') is None and not WHEELS.exists():
        pytest.skip('needs the robot model and the pinned engine')
    demo_recorder.engine(wheels=WHEELS)
    return planner.Arm(str(ROBOT))


class Episode:
    """The parts of ``PolicyTrial`` that a continuation uses."""

    def __init__(self, arm, poses, joints):
        scene = planner.Scene((BRICK,) * len(poses), np.asarray(poses, float), [])
        self.demo = demo_recorder.Demonstration(arm, scene, 'grasp', 0, {})
        self.limits = np.asarray(arm.world.arm_limits(), float)
        self.demo.recorder.phase = 'move'
        self.demo.recorder.move([joints], 1.5)


PILE = [[.2, 0., REST, *FLAT], [.2, .05, REST, *FLAT]]


def hand(arm, x, y, z, heading=math.pi / 2):
    return np.r_[arm.ik([x, y, z], heading, arm.home), arm.opened]


def tried(arm, joints, toward, poses=PILE, tries=3):
    return list(continuation.corrections(lambda: Episode(arm, poses, joints), arm.site(toward), tries))


def test_a_free_hand_goes_straight_to_the_grasp_nearest_to_where_the_other_was_heading(arm):
    for aside in (-.004, .004):
        report, going = tried(arm, hand(arm, .19, .01, .05), hand(arm, .2 + aside, 0., .005))[-1]
        assert report['success'] and report['kind'] == 'straight'
        assert np.sign(report['grasp'][0] - .2) == np.sign(aside)
        way = np.asarray(going.recorder.requested[going.from_tick:])
        heights = [arm.site(q)[2] for q in way[:round(report['way_s'] / DT):25]]
        assert max(heights) < heights[0] + .003  # It never backs up.


def test_it_continues_at_the_speed_the_hand_had(arm):
    start, moving = hand(arm, .19, .01, .05), hand(arm, .195, .005, .04)

    def begin():
        episode = Episode(arm, PILE, start)
        episode.demo.recorder.move([moving], .8, stop=lambda: len(episode.demo.recorder.requested) >= 950)  # Halfway.
        return episode
    *_, (report, going) = continuation.corrections(begin, arm.site(hand(arm, .2, 0., .005)))
    told, first = np.asarray(going.recorder.requested), going.from_tick
    pace = np.diff(told, axis=0) / DT
    assert np.abs(pace[first - 2]).max() > .02 and report['success']
    np.testing.assert_allclose(pace[first], pace[first - 2], atol=.03)


def test_a_hand_that_touches_a_piece_backs_up_first(arm):
    down = hand(arm, .2, 0., .006)
    down[5] = planner.CLOSED + .35
    beside = down.copy()
    beside[:5] = hand(arm, .2, .0115, .006)[:5]
    episode = Episode(arm, PILE, beside)
    if not any(body > 0 for _, body, *_ in episode.demo.world.current_arm_contacts()):
        pytest.fail('the hand should touch a piece here')
    report, going = tried(arm, beside, down)[-1]
    assert report['success'] and report['kind'] == 'back up'
    sites = [arm.site(q)[2] for q in going.recorder.requested[going.from_tick::25]]
    assert max(sites) > sites[0] + .015


def test_a_piece_that_is_out_of_reach_is_reported_and_not_called_a_success(arm):
    poses = [[.2, 0., REST, *FLAT], [.2, .0081, REST, *FLAT], [.2, -.0081, REST, *FLAT], [.2163, 0., REST, *FLAT], [.1837, 0., REST, *FLAT]]
    reports = [report for report, _ in tried(arm, hand(arm, .19, .01, .05), hand(arm, .2, 0., .005), poses)]
    assert not any(report['success'] for report in reports) and reports[-1]['why'].startswith('no plan')


def test_a_piece_already_between_the_jaws_is_lifted_without_letting_go(arm):
    held = {}

    def begin():
        """The planner's own grasp, stopped a moment after the jaws closed."""
        episode = Episode(arm, PILE, hand(arm, .19, .01, .05))
        going = continuation.Continuation(episode, arm.site(hand(arm, .2, 0., .005)))
        going.look()
        episode.demo.plan = going.choose()
        going.lift = lambda joints: None
        going.pick()
        held['pressed'] = continuation.both_jaws_press(episode.demo.recorder)
        episode.demo.recorder.phase = 'move'
        return episode
    begin()
    assert held['pressed']
    report, going = list(continuation.corrections(begin, arm.site(hand(arm, .2, 0., .005)), pressed=True))[-1]
    assert report['success'] and report['kind'] == 'carry on'
    assert np.asarray(going.recorder.requested[going.from_tick:])[:, 5].max() <= planner.CLOSED + 1e-6


def test_only_closing_all_the_way_counts_as_closing(arm):
    targets = np.linspace(hand(arm, .19, .01, .05), hand(arm, .2, 0., .02), 50)
    targets[:, 5] = np.linspace(1.7, .4, 50)
    assert continuation.shut(targets) is None
    np.testing.assert_allclose(continuation.aim(arm, targets), arm.site(targets[-1]))
    targets[30:, 5] = np.linspace(targets[30, 5], planner.CLOSED, 20)
    targets[10:31, 5] = targets[10, 5]
    assert continuation.shut(targets) > 40
    np.testing.assert_allclose(continuation.aim(arm, targets), arm.site(targets[30]), atol=1e-6)
    targets[:, 5] = planner.CLOSED  # Still closed after a miss: it heads for where it goes.
    np.testing.assert_allclose(continuation.aim(arm, targets), arm.site(targets[-1]))
