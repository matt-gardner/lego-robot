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
        demo_recorder.engine(wheels=HOME / 'data/engine')
    except demo_recorder.EngineSettings as error:
        pytest.skip(f'run this file alone: {error}')
    from so101 import arm_planner as planner
    from so101.play.piles import Piles
    from so101.play.table import Table

    record = Piles(HOME / 'data', INDEX).record('pile_1322')
    table = Table(planner.Arm(str(ROBOT)))
    table.load(dict(parts=[record['raw'][name] for name in record['parts']], poses=record['poses'], walls=[tuple(wall) for wall in record['walls']]))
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
    assert min(gap for *_, gap in (contact[:3] for contact in table.demo.world.current_contacts())) > -.0003
    table.still()  # A picture can be taken of it.


def test_the_robot_moves_and_the_pile_stays_as_it_was(table):
    from so101.play.base import seen_from
    from so101.play.table import Refused

    before = np.array(table.state()['bodies'])
    base = [.05, .03, .1]
    state = table.stand(base)
    np.testing.assert_allclose(seen_from(base, state['bodies'], back=True)[:, :3], before[:, :3], atol=1e-6)
    assert len(table.walls) == len(table.first_walls) and state['joints'] == pytest.approx(table.home)
    with pytest.raises(Refused):
        table.stand([*before[5, :2], 0.])  # On a piece.
    assert table.state()['base'] == base
    assert table.restore_pile()['base'] == [0., 0., 0.]
    np.testing.assert_allclose(table.state()['bodies'], before, atol=1e-6)
