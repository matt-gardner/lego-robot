"""The starting point follows success: moves, limits, shares. usage: pytest test_rl_levels.py"""
import numpy as np
import pytest

import rl_levels as l


class Recording(dict):
    """Rest at 0.5 s, the grip REACH seconds later; a camera frame every 1/30 s."""
    def __init__(self, reach=4.5):
        n = int((.5 + reach + 3) / .002)
        phase = np.array(['approach'] * n, dtype='<U10')
        phase[:250], phase[250 + int(reach / .002):] = 'settle', 'close'
        super().__init__(tick_phase=phase)
        self.observation_ticks = np.round(np.arange(0, n * .002, 1 / 30) / .002).astype(int)


def made(rows, state=None, reach=4.5, ahead=20):
    asked = []
    return l.Levels(lambda row: Recording(reach), asked.append, state, ahead), asked, rows


def row(i, command='place', **more):
    return dict(name=f'r{i}', command=command, trajectory=f'pile_{i:04}/t', kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), pieces=50, before_s=4.5, **more)


def filled(count=40, state=None, ahead=20, **more):
    tasks, asked, rows = made([row(i, **more) for i in range(count)], state, ahead=ahead)
    for r in rows:
        tasks.add(r)
    return tasks, asked


def played(tasks, won, kind='place ordinary', starts=1, of=8):
    """``starts`` starts at the kind's level with ``won`` of ``of``."""
    names = []
    for _ in range(starts):
        name = f'p{len(tasks.rows)}'
        base = dict(row(0), **{'place goal far': dict(goal_mm=280), 'place piece far': dict(piece_mm=290)}.get(kind, {}), **(dict(command='grasp') if kind == 'grasp' else {}))
        tasks.rows[name], tasks.at[name] = dict(base, name=name, base=name), tasks.now(kind)
        names.append(name)
    return tasks.record(names, [(won, of)] * starts)


def test_begins_where_it_was_measured():
    tasks, _ = filled()
    assert [l.LEVELS[tasks.now(k)] for k in ('place ordinary', 'place piece far', 'place goal far', 'grasp')] == ['rest', 'rest', 3.5, 'rest']


def test_moves_closer_and_back_only_after_enough_tries():
    tasks, _ = filled()
    assert played(tasks, 1, starts=5) == {} and tasks.now('place ordinary') == 3
    assert 'place ordinary' in played(tasks, 1) and tasks.now('place ordinary') == 2
    assert tasks.tries['place ordinary'] == []  # Counted anew at the new level.
    assert played(tasks, 8, starts=5) == {}
    assert played(tasks, 8) and tasks.now('place ordinary') == 3
    assert played(tasks, 8, starts=8) == {} and tasks.now('place ordinary') == 3  # No further than rest.


def test_a_lost_try_does_not_hold_it_for_good():
    tasks, _ = filled()
    assert played(tasks, 1, starts=6, of=7) == {}
    assert played(tasks, 1, of=7) and tasks.now('place ordinary') == 2


def test_the_limits_themselves_do_not_move_it():
    tasks, _ = filled()
    tasks.level['grasp'] = 1
    assert played(tasks, 8, 'grasp', 5, of=10) == {} and tasks.now('grasp') == 1  # 80% is not over 80%.
    tasks.tries.clear()
    assert played(tasks, 7, 'grasp', 5, of=20) == {} and tasks.now('grasp') == 1  # 35% is not under 35%.


def test_not_closer_than_the_closest_and_kinds_do_not_touch_each_other():
    tasks, _ = filled()
    for _ in range(5):
        played(tasks, 0, 'place goal far', 6)
    assert tasks.now('place goal far') == 0 and tasks.now('place ordinary') == tasks.now('place piece far') == tasks.now('grasp') == 3


def test_only_tries_at_the_level_count():
    tasks, _ = filled()
    names = [f'x{i}' for i in range(6)]
    for name in names:
        tasks.rows[name], tasks.at[name] = dict(row(0), name=name, base=name), 2
    assert tasks.record(names, [(0, 8)] * 6) == {} and tasks.now('place ordinary') == 3


@pytest.mark.parametrize('level', [0, 1, 2, 3])
def test_half_of_every_ten_from_rest_and_most_others_at_the_level(level):
    tasks, asked = filled(200, dict(level={'place ordinary': level}), ahead=200)
    tasks.plan(np.random.default_rng(0))
    at = [tasks.at[n] for n in tasks.planned]
    assert len(at) == 200 and all(sum(a == 3 for a in at[i:i + 10]) >= 5 for i in range(0, 200, 10))
    others = [a for a in at if a != 3]
    if level < 2:
        assert np.mean([a == level for a in others]) > .6 and max(others) <= level + 1
    assert [tasks.rows[n]['base'] for n in tasks.planned] == [f'r{i}' for i in range(200)]  # The list's order stays.


def test_a_closer_start_lies_before_the_grip_with_the_piece_on_the_table():
    tasks, asked = filled(40, dict(level={'place ordinary': 1}))
    tasks.plan(np.random.default_rng(1))
    late = [r for r in asked if r['kind'] == 'late']
    assert late and all(r['late']['phase'] == 'close' and r['late']['offset_s'] == -r['before_s'] < 0 for r in late)
    assert all(r['late']['phase'] == 'approach' for r in asked if r['kind'] == 'whole')


def test_what_a_short_recording_lacks_begins_further_back():
    tasks = l.Levels(lambda r: Recording(2.), lambda r: None, dict(level={'place ordinary': 2}), 10)
    for i in range(10):
        tasks.add(row(i))
    tasks.plan(np.random.default_rng(0))
    assert all(tasks.at[n] in (3,) for n in tasks.planned)


def test_no_gap_is_jumped_and_a_refused_one_goes():
    tasks, _ = filled(30)
    tasks.plan(np.random.default_rng(0))
    a, b, c, d = tasks.planned[:4]
    assert tasks.ready({a: 'ready', b: 'asked', c: 'ready'}) == [a]
    assert tasks.ready({a: 'ready', b: 'refused: no', c: 'ready', d: 'asked'}) == [a, c] and b not in tasks.planned


def test_level_and_tries_survive_a_restart():
    tasks, _ = filled()
    played(tasks, 1, starts=6)
    played(tasks, 4, starts=2)
    again, _ = filled(state=tasks.state())
    assert again.now('place ordinary') == 2 and again.tries['place ordinary'] == [[4, 8]] * 2 and again.words()['place ordinary'] == [3.5, 8, 16]


def test_kinds_of_an_older_run_are_left_behind():
    tasks, _ = filled(state=dict(level={'grasp 80+': 4, 'place goal far': 1}, tries={'grasp 80+': [[8, 8]]}))
    assert tasks.level == {'place goal far': 1} and tasks.tries == {}
