"""The larger target area of the play page, and what the planner does for a hand that a person put at a piece."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('scipy')

from so101.play.area import freest_spot
from so101.play.table import explain

HOME = Path('/mnt/dockyard/lego-robot-data')
ROBOT = HOME / 'data/robot/robot-6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176.json'
INDEX = HOME / 'play/prepared/index.json'
PIECE = np.array([[x, y, 0.] for x in (-.008, .008) for y in (-.008, .008)])


def block(x, y, half=.01):
    steps = np.arange(-half, half + 1e-9, .002)
    return np.array([[x + a, y + b, 0.] for a in steps for b in steps])


def test_a_free_area_is_aimed_at_in_its_middle_and_a_taken_one_beside_what_lies_there():
    area = (.2, .1, .06)
    assert freest_spot(PIECE, np.zeros((0, 3)), area) == pytest.approx([.2, .1])
    spot = np.array(freest_spot(PIECE, block(.2, .1), area))
    assert np.linalg.norm(spot - area[:2]) <= .052 + 1e-9
    assert np.linalg.norm(block(.2, .1)[:, :2] - spot, axis=1).min() > .0113 + .011  # Its corners, and the fingers.


def test_a_full_area_still_has_a_spot_but_one_out_of_reach_has_none():
    area = (.2, .1, .04)
    assert freest_spot(PIECE, block(.2, .1, .08), area) is not None
    assert freest_spot(PIECE, np.zeros((0, 3)), area, lambda spot: False) is None
    assert freest_spot(PIECE, np.zeros((0, 3)), area, lambda spot: spot[0] > .215)[0] > .215


def test_the_verdict_speaks_of_the_area():
    outcome = dict(success=False, failure='time limit', furthest='lifted the piece', measured={}, area_error_mm=75., progress=dict(most_lift_mm=40., final_goal_error_mm=70.))
    assert '1.5 cm outside the area' in explain('place', outcome, [.2, .1, .06])
    assert 'inside the area' in explain('place', dict(outcome, success=True, area_error_mm=30.), [.2, .1, .06])


@pytest.fixture
def load():
    if not ROBOT.is_file() or not INDEX.is_file():
        pytest.skip('needs the robot model and the piles')
    from so101 import demo_recorder
    try:
        demo_recorder.engine(demo_recorder.REALTIME_ENGINE, wheels=HOME / 'data/engine')
    except demo_recorder.EngineSettings as error:
        pytest.skip(f'run this file alone: {error}')
    from so101 import arm_planner as planner
    from so101.play.piles import Piles
    from so101.play.table import Table, on_wide_table

    def load(pile, base=(0., 0., 0.), joints=None):
        record = Piles(HOME / 'data', INDEX).record(pile)
        table = Table(on_wide_table(planner.Arm(str(ROBOT))))
        table.load(dict(parts=[record['raw'][name] for name in record['parts']], poses=record['poses'], walls=[]))
        if any(base):
            table.stand(list(base))
        if joints is not None:
            table.move(joints, True)
        return table
    return load


def planned(table):
    told = dict(done=False)
    while not told['done']:
        told = table.plan()
    if told['found']:
        state = table.follow()
        while 'ended' not in state:
            state = table.follow()
        told['ended'] = state['ended']
    return told


def tile(load, start):
    """A 6 x 6 tile that lies on others, its edge free on one side, as a person left it on the play page."""
    kept = json.loads((Path(__file__).parent / 'fixtures/tile_on_a_pile_from_two_starts.json').read_text())[start]
    table = load('pile_1283')
    table.q, table.jaw_set = np.array(kept['joints']), True
    table._fresh(np.array(kept['bodies']))
    table.begin('place', 28, kept['goal'])
    return table


def test_a_hand_put_round_a_tile_by_hand_just_closes_and_lifts(load):
    told = planned(tile(load, 'by_hand'))
    assert told['tried'] == 1 and told['ended']['success']


def test_from_elsewhere_the_planner_finds_that_nearly_flat_hand_itself(load):
    assert planned(tile(load, 'elsewhere'))['ended']['success']


def test_a_straight_rise_keeps_how_the_hand_is_turned(load):
    from so101 import grasp_continuation as grasping

    arm = load('pile_1322').arm
    joints = np.array([.8909, -.0027, 1.3018, -.8049, .0271, 0.])
    sites = np.array([arm.site(np.r_[row, 0.]) for row in grasping.straight_rise(arm, joints, .05)])
    first = arm.site(joints)
    np.testing.assert_allclose(sites[:, :2], np.tile(first[:2], (len(sites), 1)), atol=5e-4)
    assert sites[-1, 2] - first[2] == pytest.approx(.05, abs=5e-4)
    assert max(grasping.turn_between(first[3:], site[3:]) for site in sites) <= grasping.RISE_TURN


def test_a_piece_may_be_let_go_on_top_of_others_in_an_area(load):
    table = load('pile_1322')
    bodies = np.array(table.state()['bodies'])
    from so101 import arm_planner as planner
    clouds = planner.Scene(table.parts, bodies, []).clouds
    target, under = 7, 6
    middle = planner.box_centre(clouds[under])[:2].tolist()
    assert table.begin('place', target, middle, area=.02)['area'][2] == .02
    told = planned(table)
    assert told['ended']['success'] and told['ended']['area_error_mm'] <= 20
    assert planner.Scene(table.parts, np.array(table.state()['bodies']), []).clouds[target][:, 2].min() - planner.TABLE_Z > .002  # It lies on the other.
