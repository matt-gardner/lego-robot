"""Going on with a grasp from the middle of another hand's motion, with the real robot model and engine."""
import importlib.util
import math

import numpy as np
import pytest

pytest.importorskip('scipy')
from scipy.spatial import cKDTree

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
    assert continuation.leg_seconds(.05, .005, True) < .2 + 1e-9 and continuation.leg_seconds(0., 0., True) == continuation.LEAST_S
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


def test_a_low_free_hand_goes_straight_to_the_grasp_nearest_to_where_the_other_was_heading(arm):
    for aside in (-.004, .004):
        report, going = tried(arm, hand(arm, .19, .01, .025), hand(arm, .2 + aside, 0., .005))[-1]
        assert report['success'] and report['kind'] == 'straight'
        assert np.sign(report['grasp'][0] - .2) == np.sign(aside)
        way = np.asarray(going.recorder.requested[going.from_tick:])
        heights = [arm.site(q)[2] for q in way[:round(report['way_s'] / DT):25]]
        assert max(heights) < heights[0] + .003  # It never backs up.


def test_any_other_free_hand_stops_above_the_piece_turned_and_then_goes_straight_down(arm):
    for x, y, z, heading, stop in ((.18, -.04, .08, math.pi / 2, .05), (.2, .03, .07, math.pi / 2, .05), (.2, .08, .03, math.pi / 2, None)):
        start = hand(arm, x, y, z, heading)
        report, going = tried(arm, start, start, [PILE[0], [.2, -.12, REST, *FLAT]])[-1]
        assert report['success'] and report['kind'] == 'as recorded'
        phases, q = np.array(going.recorder.tick_phase), np.asarray(going.recorder.q)
        down, close = (int(np.flatnonzero(phases == name)[0]) for name in ('descend', 'close'))
        above, end = arm.site(q[down]), arm.site(q[close])
        assert np.linalg.norm(above[:2] - end[:2]) < .006 and continuation.turn_between(above[3:], end[3:]) < math.radians(4)
        assert np.linalg.norm(arm.site(q[down + 10])[:3] - arm.site(q[down - 10])[:3]) / (20 * DT) < .03  # It rests there.
        if stop:
            assert abs(above[2] - end[2] - stop) < .004
        else:  # Low but far away: it does not rise to the usual height.
            assert above[2] - end[2] < .04


def test_the_border_depends_on_the_hand_and_the_piece_alone():
    points = np.array([[.19, -.01, 0.], [.21, .01, .01]])
    for hand_at, low in (((.2, 0., .034), True), ((.2, 0., .036), False), ((.239, 0., .02), True), ((.241, 0., .02), False)):
        assert continuation.low_beside(np.array(hand_at), points) is low


def test_time_left_is_that_of_a_minimum_jerk_motion():
    for u in (0., .2, .5, .8):
        s, pace = u ** 3 * (10 - 15 * u + 6 * u * u), 30 * u ** 2 * (1 - u) ** 2 / 2.5
        assert abs(continuation.time_left(2.5, np.full(5, 1 - s), np.full(5, pace)) - (1 - u) * 2.5) < .01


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


def test_low_beside_the_piece_it_hardly_rises(arm):
    for x, y in ((.2, .03), (.17, 0.), (.225, -.02)):
        report, going = tried(arm, hand(arm, x, y, .014), hand(arm, x, y, .014), [PILE[0], [.2, .12, REST, *FLAT]])[-1]
        assert report['success'] and report['kind'] in ('straight', 'small move')
        way = going.recorder.requested[going.from_tick:][:round(report['way_s'] / DT)]
        assert max(arm.site(q)[2] for q in way[::25]) < .014 + report['bend_mm'] / 1e3 + .003 and report['bend_mm'] <= 10


def test_a_hand_that_rests_at_a_grasp_closes_at_once(arm):
    grasp = np.array(tried(arm, hand(arm, .19, .01, .02), hand(arm, .2, 0., .005))[-1][0]['grasp_joints'])
    for aside, still in ((0., True), (.002, True), (.012, False)):  # In place, nearly, and clearly beside it.
        start = np.r_[continuation.move_hand(arm, grasp, (0., aside, 0.)), grasp[5]]

        def begin():
            episode = Episode(arm, PILE, start)
            episode.demo.recorder.settle_at(start)
            episode.demo.recorder.hold(.3)
            return episode
        report, going = next(continuation.corrections(begin, arm.site(start)))
        assert (report['kind'] == 'carry on') is still
        if still:
            assert report['success'] and going.recorder.tick_phase[going.from_tick] == 'close'


def test_a_plan_that_leads_nowhere_closes_at_once(arm, monkeypatch):
    """However ``in_place`` judges, a hand that stands where its plan ends must not be told to wait and close later, again and again."""
    grasp = np.array(tried(arm, hand(arm, .19, .01, .02), hand(arm, .2, 0., .005))[-1][0]['grasp_joints'])
    monkeypatch.setattr(continuation.Continuation, 'in_place', lambda self: False)

    def begin(at=grasp):
        episode = Episode(arm, PILE, grasp)
        episode.demo.recorder.settle_at(at, rounds=4)
        episode.demo.recorder.hold(.3)
        return episode
    for _ in range(3):  # Until the nearest grasp is where the hand stands.
        going = continuation.Continuation(begin(grasp), arm.site(grasp))
        going.look()
        plan = going.choose()
        grasp = np.r_[plan['at'], plan['opened']]
    report, going = list(continuation.corrections(lambda: begin(grasp), arm.site(grasp)))[-1]
    assert report['success'] and report['kind'] in ('straight', 'small move')
    assert going.recorder.tick_phase[going.from_tick] == 'close'


def test_a_hand_already_told_to_close_all_the_way_lifts_without_closing_again(arm):
    grasp = np.array(tried(arm, hand(arm, .19, .01, .02), hand(arm, .2, 0., .005))[-1][0]['grasp_joints'])
    for held in (.1, .5):
        def begin():
            episode = Episode(arm, PILE, grasp)
            episode.demo.recorder.settle_at(grasp)
            episode.demo.recorder.move([np.r_[episode.demo.recorder.request[:5], planner.CLOSED]], 1.)
            episode.demo.recorder.hold(.5)
            orders = episode.demo.recorder.requested
            for tick in range(1, 501):  # Told to close all the way only ``held`` seconds ago.
                orders[-tick] = np.r_[orders[-tick][:5], planner.CLOSED + .1 * (tick * DT > held)]
            return episode
        report, going = next(continuation.corrections(begin, arm.site(grasp), pressed=True))
        phases = np.array(going.recorder.tick_phase[going.from_tick:])
        assert report['success'] and report['kind'] == 'carry on'
        assert abs(int(np.flatnonzero(phases == 'lift')[0]) * DT - max(0., .3 - held)) < .02


def test_low_hands_reach_the_grasp_as_fast_as_recordings_move():
    assert continuation.leg_seconds(0., .05) == pytest.approx(1.5) and continuation.leg_seconds(1.9, 0.) == pytest.approx(2.5)
    assert continuation.leg_seconds(0., .015) == pytest.approx(.45) and continuation.leg_seconds(0., .001) == continuation.LEAST_S


def test_a_standing_hand_gets_going_at_once_and_a_wound_up_order_is_taken_back_on_the_way(arm):
    for ahead in (0., .03):
        start = hand(arm, .2, .02, .012)

        def begin():
            episode = Episode(arm, [PILE[0], [.2, -.12, REST, *FLAT]], start)
            episode.demo.recorder.hold(.5)
            episode.demo.recorder.request = np.r_[continuation.move_hand(arm, start, (0., ahead, 0.)), start[5]] if ahead else episode.demo.recorder.request
            return episode
        *_, (report, going) = continuation.corrections(begin, arm.site(start))
        q, first = going.recorder.q, going.from_tick
        close = first + int(np.flatnonzero(np.array(going.recorder.tick_phase[first:]) == 'close')[0])
        end = arm.site(q[close])[:3]
        whole, left = (np.linalg.norm(arm.site(q[t])[:3] - end) for t in (first, first + 250))
        assert report['success'] and left < .5 * whole and (close - first) * DT < 1.


def test_a_hand_that_stands_higher_near_the_piece_gets_going_at_once_but_not_one_right_above_it_or_far_away(arm):
    gone = {}
    for name, x, y, z in (('near', .2, .05, .04), ('above', .2, 0., .05), ('far', .2, .1, .08)):
        start = hand(arm, x, y, z)

        def begin():
            episode = Episode(arm, [PILE[0], [.2, -.12, REST, *FLAT]], start)
            episode.demo.recorder.hold(.5)
            return episode
        *_, (report, going) = continuation.corrections(begin, arm.site(start))
        assert report['success'] and report['kind'] == 'as recorded'
        q, first = going.recorder.q, going.from_tick
        gone[name] = np.linalg.norm(arm.site(q[first + 250])[:3] - arm.site(q[first])[:3])
    assert gone['near'] > .018 and gone['above'] < .013 and gone['far'] < .015, gone


def test_a_sinking_hand_comes_down_while_it_turns(arm):
    start, down = hand(arm, .2, .02, .045), {}
    toward = arm.site(start)

    def begin():
        episode = Episode(arm, [PILE[0], [.2, -.12, REST, *FLAT]], start)
        episode.demo.recorder.hold(.5)
        return episode
    for make in (continuation.Early, continuation.Sinking):
        *_, (report, going) = continuation.corrections(begin, toward, make=make)
        assert report['success']
        q, first = going.recorder.q, going.from_tick
        down[make] = arm.site(q[first])[2] - arm.site(q[first + 250])[2], report['kind']
    assert down[continuation.Early][1] == 'as recorded' and down[continuation.Sinking][1] == 'straight'
    assert down[continuation.Sinking][0] > .008 and down[continuation.Sinking][0] > 2 * down[continuation.Early][0], down


def test_a_hand_on_another_course_starts_to_turn_at_once_with_early_and_a_far_one_at_rest_does_not(arm):
    pile, end = [PILE[0], [.2, -.12, REST, *FLAT]], hand(arm, .2, .1, .08)

    def rolling():
        """The wrist still rolls the wrong way."""
        episode = Episode(arm, pile, end - np.r_[0., 0., 0., 0., .3, 0.])
        for k in range(150):
            episode.demo.recorder.request = end - np.r_[0., 0., 0., 0., .3 - (k + 1) * DT, 0.]
            episode.demo.recorder.tick()
        return episode

    def resting():
        episode = Episode(arm, pile, end)
        episode.demo.recorder.hold(.5)
        return episode

    done = {}
    for name, begin, make in (('soft', rolling, continuation.Continuation), ('early', rolling, continuation.Early), ('rest', resting, continuation.Continuation), ('early rest', resting, continuation.Early)):
        *_, (report, going) = continuation.corrections(begin, arm.site(end), make=make)
        assert report['success'], (name, report)
        done[name] = np.asarray(going.recorder.requested)[going.from_tick:]
    left = {name: np.linalg.norm(way[250, :5] - way[-1, :5]) for name, way in done.items()}
    assert left['early'] < left['soft'] - .05, left
    np.testing.assert_array_equal(done['rest'], done['early rest'])


def test_the_quick_way_keeps_the_path_the_first_speed_and_the_limits(arm):
    a, b = hand(arm, .2, .03, .02), hand(arm, .2, 0., .01)
    way = np.vstack([a, continuation.quick_way(arm, [a, b], np.zeros(6), [1.])])
    sites = np.array([arm.site(q)[:3] for q in way])
    pace = np.linalg.norm(np.diff(sites, axis=0), axis=1) / DT
    np.testing.assert_allclose(way[-1], b, atol=1e-12)
    assert pace.max() < 1.05 * continuation.PEAK[1] and pace[0] < .003 and pace[-1] < .003 and pace[75] > .9 * continuation.PEAK[1]
    moving = np.vstack([a, continuation.quick_way(arm, [a, b], np.full(6, .05), [1.])])
    np.testing.assert_allclose((moving[1] - moving[0]) / DT, np.full(6, .05), atol=.01)
    np.testing.assert_allclose(moving[-1], b, atol=1e-9)


def test_a_hand_that_begins_blocked_moves_too_little_in_its_first_tick_to_come_free(arm):
    rng, low, high = np.random.default_rng(5), *np.asarray(arm.world.arm_limits(), float).T
    for _ in range(150):
        points = list(rng.uniform(low, high, (rng.integers(2, 4), 6)))
        if rng.random() < .5:  # Near to each other, where a way is shortest.
            points = [points[0], *(np.clip(points[0] + rng.normal(0, .03, 6), low, high) for _ in points[1:])]
        sites = [arm.site(q)[:3] for q in points]
        seconds = [continuation.leg_seconds(np.abs(b - a)[:5].max(), np.linalg.norm(y - x), last=i == len(points) - 2) for i, (a, b, x, y) in enumerate(zip(points, points[1:], sites, sites[1:]))]
        speed = rng.uniform(-2., 2., 6)
        for way, at in ((continuation.smooth_way(points, speed, seconds), speed), (continuation.quick_way(arm, points, speed * .05, seconds), speed * .05)):
            assert np.abs(way[0] - points[0] - at * DT).max() < 1e-4
            moved = np.array([np.asarray(arm.world.arm_fk(q.tolist()), float)[:, :3] for q in (way[0], points[0] + at * DT)])
            assert np.linalg.norm(moved[0] - moved[1], axis=1).max() < continuation.BEGINS / 2


def test_surely_hit_is_hit_from_everywhere_near_and_a_shallow_hit_is_not_sure(arm):
    q = np.array([0., -.4, .6, .8, 0., arm.opened])
    link, kind, position, turn, shapes, _ = next(shape for shape in arm.shapes if shape[0] == planner.FINGERS[0])
    frame = np.asarray(arm.world.arm_fk(q.tolist())[link], float)
    inside = frame[:3] + planner.rotation(frame[3:]) @ (position + turn @ (shapes[True].points.mean(0) if kind == 'mesh' else np.zeros(3)))
    out = np.array([0., 1., 0.])
    steps = [inside + out * mm / 1e3 for mm in np.arange(0., 60., .1)]
    hit = [arm.hits(q, cKDTree([p]), touch=True) for p in steps]
    sure = [arm.surely_hits(q, cKDTree([p]), True, .0005) for p in steps]
    assert sure[0] and not any(s and not h for s, h in zip(sure, hit))
    edge = max(i for i, h in enumerate(hit) if h)
    assert not sure[edge]


def test_a_stuck_hand_starts_from_where_it_is_and_not_from_its_order(arm):
    here, ordered, pile = hand(arm, .2, .03, .02), hand(arm, .2, .09, .02), [PILE[0], [.2, -.12, REST, *FLAT]]

    def begin():
        """Something held the hand up while its order went on."""
        episode = Episode(arm, pile, here)
        episode.demo.recorder.hold(.2)
        episode.demo.recorder.request = ordered.copy()
        return episode
    assert continuation.is_stuck(begin().demo.recorder, arm)
    *_, (report, going) = continuation.corrections(begin, arm.site(here))
    way = [arm.site(q)[1] for q in going.recorder.q[going.from_tick:][:round((report['way_s'] + continuation.LET_UP_S) / DT):10]]
    assert report['success'] and max(way) < .07  # Nothing holds this one in truth, so it starts toward its order before that is back.
    moving = Episode(arm, pile, hand(arm, .2, .08, .05))
    moving.demo.recorder.move([here], .6, stop=lambda: len(moving.demo.recorder.requested) >= 1000)
    assert not continuation.is_stuck(moving.demo.recorder, arm)  # It only trails.


def test_asked_again_while_the_jaws_close_it_never_opens_them(arm):
    """One jaw reaches the piece before the other. Opening again there would go on for ever."""
    grasp = np.array(tried(arm, hand(arm, .19, .01, .02), hand(arm, .2, 0., .005))[-1][0]['grasp_joints'])
    grasp[:5] = continuation.move_hand(arm, grasp, (0., -.003, 0.))
    touching = 0
    for asked_s in (.4, .5, .55, .6, .65, .7, .8):
        def begin():
            episode = Episode(arm, PILE, grasp)
            episode.demo.recorder.settle_at(grasp)
            closing = np.linspace(episode.demo.recorder.request, np.r_[episode.demo.recorder.request[:5], planner.CLOSED], round(1. / DT) + 1)[1:]
            for order in closing[:round(asked_s / DT)]:
                episode.demo.recorder.request = order
                episode.demo.recorder.tick()
            return episode
        episode = begin()
        pressed = continuation.both_jaws_press(episode.demo.recorder)
        touching += not pressed and bool(continuation.arm_touches(episode.demo.world))
        report, going = next(continuation.corrections(begin, arm.site(grasp), pressed=pressed))
        orders = np.asarray(going.recorder.requested[going.from_tick - 1:])[:, 5]
        assert report['success'] and report['kind'] == 'carry on' and np.diff(orders).max() < 1e-6
        assert going.recorder.tick_phase[going.from_tick:].index('lift') * DT < 1.35 - asked_s / 2  # It goes on closing and does not begin again.
    assert touching


def test_a_lift_goes_on_and_ends_where_it_would_have(arm):
    start = np.array(tried(arm, hand(arm, .19, .01, .02), hand(arm, .2, 0., .005))[-1][0]['grasp_joints'])
    for raised_s in (.6, .9):
        def begin():
            episode = Episode(arm, PILE, start)
            recorder = episode.demo.recorder
            recorder.settle_at(start)
            recorder.move([np.r_[recorder.request[:5], planner.CLOSED]], 1.)
            recorder.hold(.3)
            way = continuation.smooth_way([recorder.request, np.r_[continuation.move_hand(arm, recorder.request, (0., 0., .05)), planner.CLOSED]], np.zeros(6), [1.5])
            for order in way[:round(raised_s / DT)]:
                recorder.request = order
                recorder.tick()
            return episode
        report, going = next(continuation.corrections(begin, arm.site(start), pressed=True))
        lift = np.flatnonzero(np.array(going.recorder.tick_phase[going.from_tick:]) == 'lift')
        assert report['success'] and report['kind'] == 'carry on'
        assert (lift[-1] - lift[0]) * DT < 1.5 - raised_s + .3 + .15
        assert .04 < arm.site(going.recorder.requested[going.from_tick + lift[-1]])[2] - arm.site(start)[2] < .06


def test_a_hand_that_touches_a_piece_moves_as_little_as_needed(arm):
    down = hand(arm, .2, 0., .006)
    down[5] = planner.CLOSED + .35
    beside = down.copy()
    beside[:5] = hand(arm, .2, .0115, .006)[:5]
    episode = Episode(arm, PILE, beside)
    if not any(body > 0 for _, body, *_ in episode.demo.world.current_arm_contacts()):
        pytest.fail('the hand should touch a piece here')
    everything = tried(arm, beside, down)
    report, going = everything[-1]
    assert report['success'] and report['kind'] == 'small move'
    assert all(report['whole_cost_mm'] <= other['whole_cost_mm'] for other, _ in everything if other['success'])
    sites = [arm.site(q)[2] for q in going.recorder.requested[going.from_tick:][:round(report['way_s'] / DT):25]]
    assert max(sites) < max(sites[0], sites[-1]) + report['bend_mm'] / 1e3 + .003 and report['bend_mm'] <= 20


def test_a_piece_held_in_the_air_is_let_down_before_the_next_grasp_is_planned(arm):
    def begin():
        """The planner's own grasp, lifted 1 cm."""
        episode = Episode(arm, PILE, hand(arm, .19, .01, .05))
        going = continuation.Continuation(episode, arm.site(hand(arm, .2, 0., .005)))
        going.look()
        episode.demo.plan = going.choose()
        going.lift = lambda joints, rows: episode.demo.recorder.move([np.r_[continuation.move_hand(arm, episode.demo.recorder.request, (0, 0, .01)), planner.CLOSED]], .8)
        going.pick()
        return episode
    raised = begin().demo
    assert raised.pose[2] - raised.start[2] > .004
    report, going = list(continuation.small_move(begin, arm.site(hand(arm, .2, 0., .005)), True))[-1]
    assert report['success'] and going.demo.start[2] < REST + .001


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
        going.lift = lambda joints, rows: None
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
