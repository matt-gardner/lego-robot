"""The planner's own answer must come out right through every ruler that judges plans (after Jan 1 11:25Z). CPU; run: python -m pytest test_rulers.py"""
import numpy as np
import pytest

import byheart as b
import learn_check
import rulers


@pytest.fixture(scope='module')
def states():
    return list(learn_check.states())


def test_learn_check(states):
    """RIGHT: within 6 mm and 12 degrees, the same row."""
    from wrist_side import beside, pose
    assert len(states) > 300
    for r in states:
        k, place = rulers.closing(rulers.orders(r['sample'], r['limits']))
        plan = rulers.orders(r['sample'], r['limits'])
        assert k == r['row'] and np.linalg.norm(place - r['hand']) < 1e-4 and beside(pose(plan[min(k, 49)]), r['pose']) < .1


def test_distance_check():
    """The corrected distance: zero for the planner. The old one reads it some 6 mm too far beyond 80 mm; should that change, this says so."""
    rows = rulers.held_rows()
    old = []
    for r in rows:
        k, place = rulers.closing(rulers.orders(r['sample'], r['limits']))
        if k < 50 and r['depth'] >= 80:
            old.append(1e3 * float((r['grasp'] - place) @ r['ray']))
    assert -8 < np.median(old) < -5
    zero = rulers.zero_of(rows)
    for r in rows:
        k, place = rulers.closing(rulers.orders(r['sample'], r['limits']))
        if k < 50:
            assert abs(1e3 * float((r['grasp'] - place) @ r['ray']) - zero[r['name'], r['frame']]) < 1e-6


def test_wrong_ruler_is_noticed(states):
    """The ruler as it was: the hand's measured place. The planner must fail it, or this file tests nothing."""
    from so101.trajectory_data import load_trajectory
    lines = {a['trajectory']: a for a in map(__import__('json').loads, (b.P / 'loop/answered.jsonl').read_text().splitlines()) if a.get('frames')}
    good = []
    for r in states[:150]:
        t, a = load_trajectory(b.P / 'loop/answered/trajectories' / r['name']), lines.get(r['name'])
        if a is None:
            continue
        q = np.asarray(t['joint_positions_rad'], float)
        good.append(np.linalg.norm(r['hand'] - np.asarray(b.p.hand(q[min(a['frames']['closes'], len(q) - 1)]), float)) <= .006)
    assert np.mean(good) < .8
