import numpy as np

from so101 import correction_selection as selection

LEVEL = [1., 0., 0., 0.]


def row(decision, x=.2, moment='hovering', **changes):
    return dict(dict(decision=decision, kind='small move', moment=moment, moved=0., hand=np.r_[x, 0., .02, LEVEL], grasp=[.25, 0., .01, *LEVEL], rise=.005, frames=80, spreads=1., order_ahead=.2, first_choice=True), **changes)


def numbers(rows):
    chosen, left = selection.choose(rows)
    return [r['decision'] for r in chosen], left


def test_each_reason_to_leave_one_out():
    rows = [row(2), row(3, .22, frames=52), row(4, .24, first_choice=False), row(5, .26, rise=.03), row(6, .28, rise=.03, kind='straight'), row(7, .3, spreads=7.), row(8, .32, order_ahead=1.1)]
    chosen, left = numbers(rows)
    assert chosen == [2, 6] and sorted(left.values()) == [0, 1, 1, 1, 1, 1]


def test_an_abrupt_first_target_counts_more_than_a_late_one():
    before, plan = np.zeros(6), np.zeros((50, 6))
    plan[30:, 0] = np.radians(15.)
    assert selection.spreads(plan, before) < 1.01
    plan[0, 0] = np.radians(15.)
    assert 59 < selection.spreads(plan, before) < 61


def test_nearly_the_same_hand_must_get_nearly_the_same_answer():
    other = [.25, .012, .01, *LEVEL]
    assert numbers([row(2), row(3, .203, grasp=other)])[0] == []
    assert numbers([row(2), row(3, .203, rise=.015)])[0] == []
    assert numbers([row(2), row(3, .203, grasp=None, kind='carry on')])[0] == []
    assert numbers([row(2), row(3, .203, grasp=other, moved=.01)])[0] == [2]  # The piece has moved in between.
    assert numbers([row(2), row(3, .203)])[0] == [2]  # They agree; one is enough.
    assert numbers([row(2, grasp=other), row(3, .203), row(4, .204), row(5, .201)])[0] == [3]  # One odd answer among four.


def test_no_attempt_fills_the_set():
    rows = [row(k, .1 + .01 * k) for k in range(2, 14)] + [row(20, .4, 'early'), row(21, .42, 'early')]
    chosen, left = numbers(rows)
    assert chosen == [2, 3, 4, 5, 6, 20] and left['enough like it'] == 8


def test_an_attempt_is_described_by_the_measured_motion():
    sites = np.array([[.2, 0., .02], [.21, 0., .03], [.23, 0., .01], [.23, 0., .06]])
    kept = {'site_2': sites, 'phase_2': np.array(['approach', 'approach', 'close', 'lift']), 'arm_poses_2': np.tile([0., 0., 0., *LEVEL], (4, 6, 1)),
            'joints_2': np.zeros((4, 6)), 'planner_2': np.zeros((60, 6)), 'applied_before_2': np.zeros(6)}
    done = dict(name='a', decision=2, success=True, kind='small move', stage='before contact', moved_mm=1., mm_end=9.,
                tries=[dict(grasp=[.23, .02, .01, *LEVEL]), dict(grasp=[.23, 0., .01, *LEVEL])])
    found, = selection.describe(dict(decisions=[done, dict(done, decision=3, success=False)]), kept)
    assert np.allclose([found['rise'], found['beside'], found['over'], found['side']], [.01, .03, .01, 0.])
    assert found['moment'] == 'hovering' and not found['first_choice']


def test_low_beside_the_piece_is_asked_about_first():
    places = [(.1, .1), (.12, .08), (.2, .06), (.21, .02), (.212, .02), (.25, .02), (.23, .06)]
    hands = [np.r_[x, 0., z, LEVEL] for x, z in places]
    assert selection.worth_asking(hands, np.array([.25, 0., .01]), 2) == [2, 3]
    assert selection.worth_asking(hands, np.array([.25, 0., .01]), 9) == [0, 1, 2, 3, 5, 6]
