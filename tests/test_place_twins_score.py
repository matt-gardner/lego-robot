"""What place_twins_score.py counts, on made-up recordings."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

import place_twins_score as score


def save(folder, pile, name, opening, tick=100, **entry):
    """An answer whose jaws are told -.17 until ``opening`` seconds after the decision, then .3; None: for ever."""
    place = folder / 'trajectories' / pile / name
    place.mkdir(parents=True)
    told = np.full((2000, 6), -.17)
    if opening is not None:
        told[tick + round(opening * 500):, 5] = .3
    np.savez(place / 'motion.npz', requested_joint_targets_rad=told)
    (place / 'trajectory.json').write_text(json.dumps(dict(pile_id=pile, correction=dict(dict(decision_tick=tick, differs='own', same_state=dict(id=pile)), **entry))))


@pytest.fixture
def pairs(tmp_path):
    for i, made in enumerate(('missed', 'missed', 'dropped')):
        save(tmp_path, f'pile_{i}', f'lost{i}', .3, made=made, twin=f't{i}')
        save(tmp_path, f'pile_{i}', f'held{i}', None, made='holds', twin=f't{i}')
    save(tmp_path, 'pile_8', 'at', .2, made='at the goal, still')
    save(tmp_path, 'pile_8', 'beside', 1.2, made='at the goal, still', differs='close goal')
    save(tmp_path, 'pile_9', 'alone', .3, made='missed', twin='t9')
    return score.pairs_of([tmp_path])


def test_only_whole_pairs_count(pairs):
    assert sorted(tuple(sorted(pair)) for _, pair in pairs) == [('at', 'beside'), ('dropped', 'holds'), ('holds', 'missed'), ('holds', 'missed')]


def test_planner_and_policies_that_do_not_look(pairs):
    rows = [row for _, pair in pairs for row in pair.values()]
    shares = lambda plans: {name: value['share'] for name, value in score.score(pairs, plans)['0.5 s'].items()}
    assert set(shares({name: jaws for name, _, jaws in rows}).values()) == {1.}
    for level in (0., .3):  # Never open, always open: half of the single questions right, no pair told apart.
        found = shares({name: np.full(50, before + level) for name, before, _ in rows})
        assert [value for name, value in found.items() if 'apart' in name] == [0., 0.] and {value for name, value in found.items() if 'apart' not in name} == {0., 1.}
        assert {row['score'] for row in score.score(pairs, {name: np.full(50, before + level) for name, before, _ in rows})['as_for_grasps'].values()} == {0.}
    assert {row['score'] for row in score.score(pairs, {name: jaws for name, _, jaws in rows})['as_for_grasps'].values()} == {1.}


def test_a_missing_plan_takes_its_pair_out(pairs):
    plans = {name: jaws for _, pair in pairs for name, _, jaws in pair.values() if name != 'held0'}
    found = score.score(pairs, plans)
    assert (found['pairs'], found['without_a_plan'], found['0.5 s']['opens after a miss']['of']) == (3, 1, 1)
