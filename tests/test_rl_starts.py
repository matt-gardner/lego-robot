"""RL starts: the front follows success, the shares hold, nothing repeats too often, and a restart continues the same way."""
import json

import pytest

from so101.rl_starts import STEP_S, WINDOW, Curriculum, Front, Start


def made(seed=0, recordings=40, **options):
    starts = [Start(f'{r}-{before:g}-{offset}', 'grasp', str(r), before, offset) for r in range(recordings) for before in (0., 1., 1.75, 2., 2.25, 3.) for offset in (0, 10)]
    starts += [Start(f'{r}-whole', 'grasp', str(r), None) for r in range(recordings)]
    return Curriculum(starts, dict(grasp=Front(2., 4.)), seed, **options)


def test_the_front_moves_one_step_after_enough_episodes_and_stays_within_reach():
    front = Front(2., 2.25)

    def after(outcomes, update):
        front.record(outcomes)
        front.decide(update)

    after([True] * (WINDOW - 1), 0)
    assert front.before_s == 2.
    after([True, None], 1)
    assert front.before_s == 2 + STEP_S and not front.seen and front.moves[0]['update'] == 1
    after([True] * WINDOW, 2)
    assert front.before_s == 2.25  # No earlier than the recordings allow.
    front.seen.clear()
    after([False] * WINDOW, 3)
    assert front.before_s == 2.
    after([True, False] * WINDOW, 4)
    assert front.before_s == 2.


def test_a_whole_update_counts_before_the_front_moves():
    course = made()
    fronts = [start for start in course.starts if course.place(start) == 'front'][:4]
    many = WINDOW // 2
    before = course.fronts['grasp'].before_s
    # The first two groups alone would move it; all four together are in the middle.
    course.record([(fronts[0], [False] * many), (fronts[1], [False] * many), (fronts[2], [True] * many), (fronts[3], [True] * many)], 1)
    assert course.fronts['grasp'].before_s == before and course.summary(1)['successes'] == dict(front=[2 * many, 4 * many])
    course.record([(start, [False] * many) for start in fronts], 2)
    assert course.fronts['grasp'].before_s == before - STEP_S and course.summary(2)['successes'] == dict(front=[0, 4 * many])


def test_it_waits_for_starts_at_the_new_front():
    course = made()
    assert course.ready(2)
    course.fronts['grasp'].before_s = 50.  # Nothing was prepared there.
    assert not course.ready(2)


def test_shares_offsets_and_uses():
    course, chosen = made(most_uses=3), []
    for update in range(10):
        now = course.choose(16)
        assert len({start.name for start in now}) == 16  # Different starts within an update.
        chosen += now
    places = [course.place(start) for start in chosen]
    assert None not in places and max(course.used.values()) <= 3
    assert .6 < places.count('front') / 160 < .88 and .1 < places.count('easier') / 160 < .3 and 0 < places.count('whole') / 160 < .12
    beside = [start.offset_mm > 0 for start, place in zip(chosen, places) if place == 'front']
    assert .35 < sum(beside) / len(beside) < .65
    assert all(start.before_s == 2. for start, place in zip(chosen, places) if place == 'front')


def test_it_says_when_starts_run_out():
    course = made(recordings=1, most_uses=1)
    with pytest.raises(RuntimeError, match='prepare more'):
        for _ in range(10):
            course.choose(4)


def test_groups_are_counted_by_place_and_only_the_front_moves_it():
    course = made()
    front, easier, whole = (next(start for start in course.starts if course.place(start) == place) for place in ('front', 'easier', 'whole'))
    course.record([(front, [True, False, None, False]), (easier, [True] * 4), (whole, [False] * 4)], 5)
    row = course.summary(5)
    assert row['groups'] == 3 and row['mixed'] == 1 and row['errors'] == 1
    assert row['successes'] == dict(front=[1, 3], easier=[4, 4], whole=[0, 4]) and len(course.fronts['grasp'].seen) == 3


def test_with_no_other_shares_every_group_starts_at_the_front():
    course = made(easier=0., whole=0.)
    assert all(course.place(start) == 'front' for start in course.choose(16)) and course.ready(16)
    course.starts = [start for start in course.starts if course.place(start) != 'front']
    assert not course.ready(1)  # Nothing stands in for the front.
    with pytest.raises(RuntimeError):
        course.choose(1)


def test_a_restart_goes_on_exactly_as_before():
    one, other = made(3), made(4)
    for update in range(3):
        for start in one.choose(8):
            one.record([(start, [True, False] * 4)], update)
    other.restore(json.loads(json.dumps(one.state())))
    assert [s.name for s in one.choose(16)] == [s.name for s in other.choose(16)] and one.state() == other.state()
