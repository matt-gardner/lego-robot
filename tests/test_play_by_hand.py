"""Dropping pieces and moving the robot by hand, with the real engine and robot model."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('scipy')

ROBOT = Path('/mnt/dockyard/lego-robot-data/data/robot/robot-6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176.json')
HOME = Path('/mnt/dockyard/lego-robot-data')
INDEX = HOME / 'play/prepared/index.json'


@pytest.fixture
def table():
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

    record = Piles(HOME / 'data', INDEX).record('pile_1322')
    table = Table(on_wide_table(planner.Arm(str(ROBOT))))
    table.load(dict(parts=[record['raw'][name] for name in record['parts']], poses=record['poses'], walls=[]))
    return table


def fall(table):
    state = table.state()
    while state['running']:
        state = table.fall()
    return state


def test_a_piece_dropped_on_another_comes_to_rest_on_or_beside_it(table):
    before = np.array(table.state()['bodies'])
    pose = before[16].copy()
    pose[:2] = before[5, :2]
    table.put(16, pose.tolist())
    after = np.array(fall(table)['bodies'])
    assert np.linalg.norm(after[16, :2] - before[5, :2]) < .03
    assert np.delete(np.linalg.norm(after - before, axis=1), [5, 16]).max() < .001
    assert after[16, 2] == pytest.approx(.0034, abs=3e-4)  # On top of the other, as deep as with the engines before. The engine's own contact query can report overlaps that are none.
    table.still()  # A picture can be taken of it.


def test_the_robot_moves_and_the_pile_stays_as_it_was(table):
    from so101.play.base import seen_from
    from so101.play.table import Refused

    before = np.array(table.state()['bodies'])
    base = [.05, .03, .1]
    state = table.stand(base)
    np.testing.assert_allclose(seen_from(base, state['bodies'], back=True)[:, :3], before[:, :3], atol=1e-6)
    assert state['joints'] == pytest.approx(table.home)
    away = np.array(table.stand([-.7, .4, 3.])['bodies'])  # Far off, the pile lies more than a metre from the foot.
    table.put(3, away[3].tolist())
    np.testing.assert_allclose(np.array(fall(table)['bodies'])[:, 2], before[:, 2], atol=1e-3)  # Nothing falls off the table.
    table.stand(base)
    with pytest.raises(Refused):
        table.stand([*before[5, :2], 0.])  # On a piece.
    assert table.state()['base'] == base
    assert table.restore_pile()['base'] == [0., 0., 0.]
    np.testing.assert_allclose(table.state()['bodies'], before, atol=1e-6)


def test_what_the_arm_cannot_get_to_is_said_at_once(table):
    from so101.play.table import Refused

    assert table.within_reach([.2, 0.]) and table.within_reach([0., -.2]) and table.within_reach([-.02, -.2])
    for spot in ([-.066, -.193], [-.2, 0.], [.55, 0.]):  # Too far round, behind the robot, too far off.
        assert not table.within_reach(spot)
        with pytest.raises(Refused, match='target spot'):
            table.begin('place', 5, spot)
    table.stand([-.6, 0., 0.])
    with pytest.raises(Refused, match='that piece'):
        table.begin('grasp', 5)


def test_a_slanted_hand_puts_a_piece_down_flat_where_an_upright_one_does_not_get_to(table):
    from so101 import arm_planner as planner

    arm, pitch, cloud = table.arm, np.radians(-30), np.array([[x, y, z] for x in (-.004, .004) for y in (-.016, .016) for z in (0., .01)])
    near = arm.ik([.3, 0., planner.TABLE_Z + .05], 0., [0., .4, 1.3, -1.6, 0., 0.], pitch)
    site, piece = arm.site(np.r_[near, 0.]), np.array([.3, 0., planner.TABLE_Z + .045, 1., 0., 0., 0.])  # It lies flat in the slanted hand.
    goal = .35 * np.array([np.cos(.5), np.sin(.5)])
    path = lambda **how: planner.carry_path(arm, site, 0., pitch, piece, cloud, goal, np.r_[near, 0.], **how)
    assert path() is None
    end = arm.site(path(slanted=True)[1][-1])
    turn = planner.rotation(end[3:]) @ planner.rotation(site[3:]).T
    there = (cloud - site[:3] + piece[:3]) @ turn.T + end[:3]
    np.testing.assert_allclose(planner.box_centre(there)[:2], goal, atol=.002)
    assert abs(there[:, 2].min() - planner.TABLE_Z) < .003 and np.ptp(there[:, 2]) < .012


def test_looser_limits_offer_more_grasps_and_only_to_a_shover(table):
    from so101 import grasp_continuation as grasping, arm_planner as planner
    from so101.play.table import SHOVES, posed

    arm = posed(table.arm, table.home)
    scene = planner.Scene(table.parts, np.array(table.state()['bodies']), [])
    count = lambda: len(grasping.recorded_grasps(arm, scene, 5, arm.site(table.home))[1])
    before = count()
    arm.shover = arm.shoving(**SHOVES[-1])
    assert count() > before
    arm.shover = None
    assert count() == before
    pose = np.array([.2, 0., .02, 1., 0., 0., 0.])
    assert grasping.failed_before(pose, (), [pose + .001 * (np.arange(7) == 0)]) and not grasping.failed_before(pose, (), [pose + .01 * (np.arange(7) == 0)])


def test_a_shoving_arm_reaches_deeper_into_neighbours_and_leaves_the_first_as_it_was(table):
    from scipy.spatial import cKDTree
    from so101 import arm_planner as planner

    arm, q = table.arm, np.r_[table.home[:5], table.arm.opened]
    kind, position, turn, shapes = next((kind, position, turn, shapes) for link, kind, position, turn, shapes, _ in arm.shapes if link == planner.FINGERS[-1] and kind == 'mesh')
    corner = max(shapes[1].points, key=np.linalg.norm)
    pose = np.asarray(arm.world.arm_fk([float(value) for value in q]), float)[planner.FINGERS[-1]]
    inside = lambda depth: cKDTree([planner.rotation(pose[3:]) @ (turn @ (corner * .999) + position) + pose[:3]])
    assert arm.hits(q, inside(0), touch=True)
    assert not arm.shoving(.01).hits(q, inside(0), touch=True)
    assert arm.touch == planner.TOUCH and arm.hits(q, inside(0), touch=True)


def test_quick_checks_of_arm_and_hand_answer_as_asking_every_point(table):
    from scipy.spatial import cKDTree
    from so101 import arm_planner as planner
    from so101 import grasp_continuation as grasping

    def plain(arm, links, moving, tree, touch):
        for link, kind, position, turn, shapes, _ in arm.shapes:
            if link in moving:
                (origin, base), soft = links[link], touch and link in planner.FINGERS
                size, margin = shapes[soft], -arm.touch if soft else planner.MARGIN
                local = (tree.data - origin - base @ position) @ (base @ turn)
                if kind == 'mesh':
                    inside = size.find_simplex(local) >= 0
                elif kind == 'box':
                    inside = (np.abs(local) <= size + margin).all(1)
                else:
                    local[:, 2] -= np.clip(local[:, 2], -size[1], size[1])
                    inside = np.linalg.norm(local, axis=1) <= size[0] + margin
                if inside.any():
                    return True
        return False
    scene, rng = planner.Scene(table.parts, np.asarray(table.demo.world.poses(), float), []), np.random.default_rng(3)
    obstacles, found = grasping.Obstacles(scene, 5), []
    for arm in (table.arm, table.arm.shoving(.008)):
        for _ in range(60):
            q = table.home + rng.normal(0, .35, 6)
            q[5] = rng.uniform(planner.CLOSED, arm.opened)
            links = [(np.asarray(pose[:3]), planner.rotation(pose[3:])) for pose in np.asarray(arm.world.arm_fk(q.tolist()), float)]
            middle, spot = arm.site(q), scene.centre(int(rng.integers(len(table.parts)))) + rng.normal(0, .02, 3)
            near = cKDTree(obstacles.others.data - spot + middle[:3])  # The pile, moved to the hand.
            for touch in (False, True):
                want = plain(arm, links, range(6), near, touch), plain(arm, links, planner.FINGERS, near, touch)
                hand = lambda: arm.hand_hits(middle[:3], planner.rotation(middle[3:]), float(q[5]), near, touch)
                assert (arm.hits(q, near, touch), hand()) == want and hand() == want[1]  # The second time it is remembered.
                found.append(want[1])
    assert .1 < np.mean(found) < .9


def test_whether_a_carried_piece_meets_another_is_told_by_the_nearest_point(table):
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from so101 import command_continuation as going

    rng = np.random.default_rng(4)
    others, answers = cKDTree(rng.uniform(0, .05, (3000, 3))), []
    for _ in range(200):
        points = rng.uniform(0, .05, (4, 3))
        answers.append(going.Place.meets(SimpleNamespace(others=others), points))
        assert answers[-1] == (others.query(points)[0].min() < going.PIECE_ROOM)
    assert {True, False} == set(answers)
