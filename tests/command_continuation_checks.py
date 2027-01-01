"""Going on with view, place and push from the middle of another hand's motion, with the real robot model and engine."""
import math

import numpy as np
import pytest

pytest.importorskip('scipy')

from grasp_continuation_checks import PILE, arm, hand  # noqa: F401 (a fixture)
from recorder_checks import FLAT, REST, block
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.arm_planner import CLOSED
from so101.demo_recorder import DT

BRICK, TILE = block('brick', .016, .008, .0096), block('tile', .016, .016, .0032)
FLAT_REST = planner.TABLE_Z + .0016


class Episode:
    """The parts of ``PolicyTrial`` that a continuation uses."""

    def __init__(self, arm, poses, joints, parts=None):
        scene = planner.Scene(tuple(parts or [BRICK] * len(poses)), np.array(poses, float), [])
        self.demo = demo_recorder.Demonstration(arm, scene, 'grasp', 0, {})
        self.limits = np.asarray(arm.world.arm_limits(), float)
        self.first = self.demo.centre()
        self.demo.recorder.phase = 'move'
        self.demo.recorder.move([joints], 1.5)


def tried(command, arm, joints, goal=None, poses=PILE, parts=None, before=None, **state):
    def begin():
        episode = Episode(arm, poses, joints, parts)
        if before:
            before(episode)
        return continuation.start_command(episode, command, 0, goal, True)
    return list(continuation.goings(command, begin, **state))


def sites(arm, going, *phases):
    recorder = going.recorder
    return np.array([arm.site(q)[:3] for q, phase in zip(recorder.requested[going.from_tick::10], recorder.tick_phase[going.from_tick::10]) if not phases or phase in phases])


def test_a_followed_line_keeps_the_first_speed_and_ends_at_rest():
    points = np.array([np.zeros(6), np.full(6, .1), np.r_[np.full(5, .3), .1]])
    speed = np.r_[np.full(5, .2), -.1]
    way = np.vstack([points[:1], continuation.follow(points, speed, .8)])
    pace = np.diff(way, axis=0) / DT
    np.testing.assert_allclose(way[-1], points[-1], atol=1e-9)
    np.testing.assert_allclose(pace[0], speed, atol=.02)
    np.testing.assert_allclose(pace[-1], 0, atol=.01)
    still = continuation.follow(points[:1], speed, .3)  # Nowhere to go: it runs out gently and comes back.
    assert np.abs(still).max() < .02 and np.abs(still[-1]).max() < 1e-9


def test_the_hands_attitude_comes_back_as_ik_takes_it(arm):
    for heading, pitch in ((.4, 0.), (.6, -.25), (-.5, -.15)):
        q = np.r_[arm.ik([.2, .03, .05], heading, arm.home, pitch), CLOSED]
        found = continuation.attitude(arm, q)
        assert abs(planner.turned_by(found[0], heading)) < .06 and abs(found[1] - pitch) < .05 and abs(found[2] - abs(pitch)) < .05


def test_the_camera_looks_at_a_point_with_little_effort(arm):
    limits, fovy = np.asarray(arm.world.arm_limits(), float), planner.camera_fovy(arm)
    start = hand(arm, .17, .03, .08)
    end = continuation.look_at(arm, np.array([.2, 0., REST]), fovy, limits, start)
    seen = planner.image_position(arm.site(end, 'wrist_cam'), [.2, 0., REST], fovy)
    np.testing.assert_allclose(seen[:2], .5, atol=.01)
    assert .07 < seen[2] < .15 and end[5] == CLOSED
    near = continuation.look_at(arm, np.array([.205, 0., REST]), fovy, limits, end)
    assert np.abs(near - end).max() < .1  # A little to the side is a little move.


def test_a_view_is_one_short_smooth_move(arm):
    start = np.r_[hand(arm, .17, .03, .08)[:5], CLOSED]
    report, going = tried('view', arm, start)[-1]
    if 'camera check' in str(report.get('why')):
        pytest.skip('needs the robot meshes')
    assert report['success'] and report['off_centre'] < .06 and report['length_mm'] < 90
    assert going.recorder.tick_phase.count('view') * DT >= 2


def grip(arm, lift):
    """Take hold of the piece as the planner does, then lift it by this much."""
    def act(episode):
        going = grasping.Continuation(episode, arm.site(hand(arm, .2, 0., .005)))
        going.look()
        episode.demo.plan = going.choose()
        going.lift = lambda joints, rows: lift and episode.demo.recorder.move([np.r_[grasping.move_hand(arm, episode.demo.recorder.request, (0, 0, lift)), CLOSED]], 1.)
        going.pick()
        episode.demo.recorder.phase = 'move'
    return act


@pytest.mark.parametrize('lift', [0., .03])
def test_a_held_piece_is_carried_on_without_letting_go(arm, lift):
    goal = [.19, -.07]
    report, going = tried('place', arm, hand(arm, .19, .01, .05), goal, before=grip(arm, lift), pressed=True, lifted=lift > 0)[-1]
    assert report['success'] and report['kind'] == 'carry' and report['goal_error_mm'] < 6
    way = sites(arm, going, 'transport')
    assert way[:, 2].max() < way[0, 2] + report['bend_mm'] / 1e3 + .004 and report['bend_mm'] <= (20 if not lift else 1)
    told = np.asarray(going.recorder.requested)
    phases = np.asarray(going.recorder.tick_phase[going.from_tick:])
    assert (told[going.from_tick:][phases == 'transport'][:, 5] <= CLOSED + 1e-6).all()


def sinking(arm, seconds=.7, aside=.008):
    """Take hold, lift, and then be on the way down again while drifting aside, broken off in the middle."""
    def act(episode):
        grip(arm, .045)(episode)
        recorder = episode.demo.recorder
        begin = recorder.request.copy()
        end = np.r_[grasping.move_hand(arm, begin, (aside, 0, -.04)), CLOSED]
        for recorder.request in grasping.smooth_way([begin, end], np.zeros(6), [1.6])[:round(seconds / DT)]:
            recorder.tick()
    return act


@pytest.mark.parametrize('off', [(-.009, 0.), (.012, 0.), (0., -.01), (.006, -.012)])
def test_a_sinking_piece_a_little_off_its_goal_is_steered_there_on_the_way_down(arm, off):
    where = {}

    def before(episode):
        sinking(arm)(episode)
        where.update(centre=episode.demo.resting_centre())
    poses = [PILE[0], [.2, .08, *PILE[1][2:]]]  # With room for the open fingers on every side.
    tried('place', arm, hand(arm, .19, .01, .05), [.2, 0.], poses, before=before, pressed=True, lifted=True)
    goal = where['centre'][:2] + off
    report, going = tried('place', arm, hand(arm, .19, .01, .05), goal.tolist(), poses, before=before, pressed=True, lifted=True)[-1]
    assert report['success'] and going.steered and report['goal_error_mm'] < 5
    recorder = going.recorder
    assert 'transport' not in recorder.tick_phase[going.from_tick:]
    first, soon = (arm.site(recorder.q[going.from_tick + ticks])[:3] for ticks in (0, 250))
    left = np.linalg.norm(off) - (soon[:2] - first[:2]) @ np.asarray(off) / np.linalg.norm(off)
    assert soon[2] < first[2] - .004 and left < .7 * np.linalg.norm(off)  # Lower and nearer after the half second that a policy carries out.
    assert np.diff([arm.site(q)[2] for q in recorder.q[going.from_tick:going.from_tick + 500:25]]).max() < .0005


def test_a_standing_hand_farther_off_still_goes_over_the_goal_first(arm):
    report, going = tried('place', arm, hand(arm, .19, .01, .05), [.2, -.02], before=grip(arm, .03), pressed=True, lifted=True)[-1]
    assert report['success'] and not going.steered and 'transport' in going.recorder.tick_phase[going.from_tick:]


def test_a_piece_already_at_its_goal_is_let_go_at_once(arm):
    def rests(episode):
        grip(arm, 0.)(episode)
        episode.demo.recorder.hold(.5)
    report, going = tried('place', arm, hand(arm, .19, .01, .05), [.2, 0.], before=rests, pressed=True)[-1]
    assert report['success'] and report['kind'] == 'let go'
    jaw = np.asarray(going.recorder.q)[going.from_tick:, 5]
    assert jaw[250] > jaw[0] + .1


def test_a_piece_not_yet_held_is_grasped_and_then_placed(arm):
    report, going = tried('place', arm, hand(arm, .19, .01, .05), [.19, -.07])[-1]
    assert report['success'] and report['kind'] == 'as recorded'
    phases = list(dict.fromkeys(going.recorder.tick_phase[going.from_tick:]))
    assert phases.index('close') < phases.index('transport') < phases.index('release')


def test_a_piece_held_in_the_air_is_never_dropped_to_grasp_it_again(arm):
    everything = tried('place', arm, hand(arm, .19, .01, .05), [.6, 0.], before=grip(arm, .03), pressed=True, lifted=True)
    assert [report['kind'] for report, _ in everything] == ['carry'] and everything[0][0]['no_plan']


def test_a_piece_held_still_over_its_goal_goes_down_at_once(arm):
    where = {}

    def still(episode):
        grip(arm, .03)(episode)
        episode.demo.recorder.hold(1.)
        where.update(centre=episode.demo.resting_centre())
    tried('place', arm, hand(arm, .19, .01, .05), [.2, 0.], before=still, pressed=True, lifted=True)
    for off in (.001, .008):  # The second one is steered to its goal on the way down.
        goal = where['centre'][:2] - [0., off]
        report, going = tried('place', arm, hand(arm, .19, .01, .05), goal.tolist(), before=still, pressed=True, lifted=True)[-1]
        assert report['success'] and report['kind'] == 'carry' and going.rests and going.steered, report
        heights = [arm.site(q)[2] for q in going.recorder.q[going.from_tick:going.from_tick + 251:250]]
        assert heights[0] - heights[1] > .008, heights


TILES = [[.2, 0., FLAT_REST, *FLAT], [.2, .12, FLAT_REST, *FLAT]]


def test_a_push_starts_from_anywhere_above(arm):
    report, going = tried('push', arm, np.r_[hand(arm, .19, .03, .05)[:5], CLOSED], [.2, -.05], TILES, [TILE] * 2)[-1]
    assert report['success'] and report['kind'] == 'as recorded' and report['goal_error_mm'] <= 8
    phases = going.recorder.tick_phase
    first = phases.index('push')
    assert 'descend' in phases[:first]
    turns = [arm.site(q)[3:] for q in (going.recorder.requested[phases.index('descend')], going.recorder.requested[first - 1])]
    assert grasping.turn_between(*turns) < math.radians(3)  # Turned before it goes down.


def behind(arm, y, x=.2):
    """The closed jaws low at this place, their broad side across the way toward -y."""
    height = continuation.TABLE_Z + .0015 + .007
    turn = math.pi / 2 - math.pi / 2
    return np.r_[arm.ik([x - planner.JAW_FACE[0], y, height], turn, arm.home), CLOSED]


def test_closed_jaws_behind_the_piece_just_go_on(arm):
    joints = behind(arm, .03)
    report, going = tried('push', arm, joints, [.2, -.05], TILES, [TILE] * 2)[-1]
    assert report['success'] and report['kind'] == 'go on' and not report['lifts']
    low = sites(arm, going, 'push')
    assert low[:, 2].max() < low[0, 2] + .006


def test_jaws_a_little_too_high_come_down_and_do_not_pass_over_a_flat_piece(arm):
    joints = behind(arm, .03)
    site = arm.site(joints)
    high = np.r_[arm.ik(site[:3] + [0, 0, .005], 0., joints), CLOSED]
    for stand in (0., .5):
        report, going = tried('push', arm, high, [.2, -.05], TILES, [TILE] * 2, before=lambda episode: episode.demo.recorder.hold(stand))[-1]
        assert report['success'] and report['kind'] == 'go on' and report['ends'][0] == 'arrived', report


def test_a_piece_that_moves_counts_as_met_even_if_no_contact_is_listed(arm):
    def blind(episode):
        recorder = episode.demo.recorder
        measure = recorder._measure

        def without():
            measure()
            recorder.touching = set()
        recorder._measure = without
    report, going = tried('push', arm, behind(arm, .03), [.2, -.07], TILES, [TILE] * 2, before=blind)[-1]
    assert report['success'] and report['ends'] == ['arrived'], report
    stopped = going.carried_out('go on', lambda: (False, dict(failure='the first stroke did not move the piece', strokes=2)))
    assert not stopped['success'] and stopped['why'] == 'the first stroke did not move the piece'


def test_a_first_stroke_that_leaves_the_piece_lying_is_no_success_however_it_ended(arm):
    def held_up_once(episode):
        slide, calls = episode.demo.slide, []

        def once(stroke, speed=0.):
            calls.append(1)
            return 'stuck' if len(calls) == 1 else slide(stroke, speed)
        episode.demo.slide = once
    reports = [report for report, _ in tried('push', arm, behind(arm, .03), [.2, -.05], TILES, [TILE] * 2, before=held_up_once)]
    assert reports and not any(report['success'] for report in reports)
    assert any(report['why'] == 'the first stroke did not move the piece' for report in reports), reports


def test_a_hand_that_leaves_the_piece_behind_or_climbs_on_it_stops_soon(arm):
    def nailed(episode):  # The piece is reported where it lay at first, as if it had got stuck.
        demo, begun = episode.demo, []
        slide, centre = demo.slide, demo.centre

        def once(stroke, speed=0.):
            if begun:
                return slide(stroke, speed)
            begun.append(centre())
            demo.centre = lambda: begun[0]
            demo.recorder.touching = {5}
            try:
                return slide(stroke, speed)
            finally:
                demo.centre = centre
        demo.slide = once
    report, going = tried('push', arm, behind(arm, .012), [.2, -.07], TILES, [TILE] * 2, before=nailed)[0]
    assert report['ends'][0] == 'slid past', report
    phases = going.recorder.tick_phase
    first = phases.index('push', going.from_tick)
    last = next(i for i in range(first, len(phases)) if phases[i] != 'push')
    hand = [arm.site(going.recorder.q[i])[:2] for i in (first, last)]
    assert np.linalg.norm(hand[1] - hand[0]) < .03


def test_on_open_table_the_jaws_go_round_without_rising(arm):
    joints = behind(arm, -.035)  # On the wrong side.
    report, going = tried('push', arm, joints, [.2, -.06], TILES, [TILE] * 2)[-1]
    assert report['success'] and report['kind'] == 'along the table'
    way = sites(arm, going, 'realign')
    assert np.ptp(way[:, 2]) < .006


def test_asked_to_the_hand_goes_over_the_piece_rather_than_round_it(arm):
    report, going = tried('push', arm, behind(arm, -.035), [.2, -.06], TILES, [TILE] * 2, over_first=True)[-1]
    assert report['success'] and report['kind'] == 'from above'
    way = sites(arm, going, 'approach')
    assert .01 < np.ptp(way[:, 2]) < .06


def test_a_standing_hand_gets_going_at_once(arm):
    joints = behind(arm, -.035)
    report, going = tried('push', arm, joints, [.2, -.06], TILES, [TILE] * 2, before=lambda episode: episode.demo.recorder.hold(.5))[-1]
    assert report['success'] and going.stands
    hands = np.array([arm.site(q)[:3] for q in going.recorder.q[going.from_tick:going.from_tick + 251:50]])
    assert np.linalg.norm(hands[-1] - hands[0]) > .005


def test_a_moving_free_hand_turns_within_the_half_second_a_policy_carries_out(arm):
    start = np.r_[hand(arm, .19, .03, .05, .8)[:5], CLOSED]

    def drift(episode):
        recorder = episode.demo.recorder
        for _ in range(100):  # Going aside at some 80 mm/s and turning.
            recorder.request = recorder.request + (np.eye(6)[0] + np.eye(6)[4]) * .4 * DT
            recorder.tick()
    shares = []
    for goal in ([.2, -.05], [.25, 0.]):  # Whichever way that has the hand turn.
        report, going = tried('push', arm, start, goal, TILES, [TILE] * 2, before=drift)[-1]
        assert report['success'] and going.stands and not going.rests
        first = going.recorder.tick_phase.index('push', going.from_tick)
        turns = [arm.site(going.recorder.q[tick])[3:] for tick in (going.from_tick, min(going.from_tick + 250, first), first)]
        whole = grasping.turn_between(turns[0], turns[2])
        if whole > math.radians(15):
            shares.append(1 - grasping.turn_between(turns[1], turns[2]) / whole)
    assert shares and min(shares) > .2, shares


def test_a_covered_piece_is_not_pushed(arm):
    poses = [[.2, 0., FLAT_REST, *FLAT], [.2, 0., FLAT_REST + .0064, *FLAT]]
    report, _ = tried('push', arm, np.r_[hand(arm, .19, .03, .08)[:5], CLOSED], [.2, -.05], poses, [TILE, BRICK])[-1]
    assert not report['success'] and 'on top' in report['why']


def test_new_goals_keep_clear_of_the_pile():
    scene = planner.Scene((TILE, TILE, BRICK), np.array([*TILES, [.16, -.05, REST, *FLAT]]), [])
    rng = np.random.default_rng(1)
    for purpose, room in (('place', .005), ('push', planner.PUSH_GAP)):
        goals = continuation.places_free(scene, 0, purpose, rng, 3)
        assert 2 <= len(goals) <= 3
        for goal in goals:
            assert np.linalg.norm(scene.others(0)[:, :2] - goal, axis=1).min() > room and .14 < np.hypot(*goal) < .27


def test_place_goals_lie_beyond_the_walls_as_seldom_as_in_recordings():
    walls = [([.2 + x, y, 0.], [.002, .1, .01] if x else [.1, .002, .01], FLAT) for x, y in ((-.1, 0.), (.1, 0.), (0., -.1), (0., .1))]
    scene = planner.Scene((TILE, TILE), np.array(TILES), walls)
    assert continuation.walled_in(scene, [.2, .05]) and not continuation.walled_in(scene, [.2, .12]) and not continuation.walled_in(scene, [.05, 0.])
    rng = np.random.default_rng(2)
    goals = [goal for _ in range(300) for goal in continuation.places_free(scene, 0, 'place', rng, 1)]
    assert len(goals) > 280 and .08 < np.mean([not continuation.walled_in(scene, goal) for goal in goals]) < .18
