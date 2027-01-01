"""Which further pieces of a pile turn_data.py --further-pieces takes."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

import turn_data
from so101 import arm_planner as planner


def box(*half):
    return json.dumps(dict(shapes=[dict(kind='box', half_extents_m=list(half), pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]))])).encode()


BRICK, LONG = box(.016, .008, .005), box(.008, .032, .005)


@pytest.mark.parametrize('part, away, taken, expected', [
    (LONG, .031, [0], True), (LONG, .029, [0], False), (box(.005, .016, .008), .05, [0], False),  # The last one is the same brick on its side.
    (LONG, .031, [0, 2], False), (LONG, .031, [], True)])
def test_a_further_piece_has_another_outline_and_lies_apart(part, away, taken, expected):
    poses = np.array([[.2, 0., .005, 1., 0., 0., 0.], [.2, away, .005, 1., 0., 0., 0.], [.2, .2, .005, 1., 0., 0., 0.]])
    scene = planner.Scene((BRICK, part, LONG), poses, [])
    assert turn_data.is_another(scene, 1, set(taken)) == expected


def test_only_whole_scenes_count(tmp_path):
    (tmp_path / 'states').mkdir()
    for number, saved in enumerate((2, 1, 3, 0)):
        (tmp_path / 'states' / f'pile_0001-{number}.json').write_text(json.dumps(dict(target=number, rows=[dict(saved='x')] * saved + [dict(result='no')])))
    (tmp_path / 'states' / 'pile_00012-9.json').write_text(json.dumps(dict(target=9, rows=[dict(saved='x')] * 2)))
    assert sorted(turn_data.scenes_of(tmp_path, 'pile_0001')) == [0, 2]
