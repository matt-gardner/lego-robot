import itertools
import json
import os
from pathlib import Path
import time

import pytest

from so101 import rl_cycles_dashboard
from so101.rl_cycles_dashboard import newest_cycles, newest_rl, rl_page

LOG = dict(update=1, update_s=100., collect_s=60., play_s=dict(deciding=30., waiting_for_pictures_or_physics=20.), learn_s=20., burst={'took_s': 10., 'steps': 4, 'corrections mask': .9, 'ordinary action': .1},
           kinds={'mixed': 1, 'all failed': 1, 'all succeeded': 0}, success=dict(grasp='1 of 2', push='0 of 2', all='1 of 4'), groups=2, mixed=1, change_mean=float('inf'), ratio_outside_clip=.4, seconds_of_successes=5., gpu_busy_in_play=.2)


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / 'outputs/rl-sft-1'
    (folder / 'attempts').mkdir(parents=True)
    (tmp_path / 'data/collection-logs/episode-tests/rl-7-train').mkdir(parents=True)
    return folder


def add(path, *rows):
    with path.open('a') as file:
        file.writelines(json.dumps(row) + '\n' for row in rows)


def kept(name, success, command, pieces):
    return dict(attempt=name, success=success, command=command, pieces=pieces, start=command, outcome=dict(furthest='succeeded' if success else 'touched the piece', episode_s=5.))


def played(name, stage, start):
    return dict(episode=name, start=start, success=stage == 'succeeded', furthest=stage, late_start=dict(phase='close', offset_s=-2.5))


def test_a_round_is_shown_from_its_first_try_to_its_log(run):
    began = int(time.time()) - 500
    server = run.parents[1] / 'data/collection-logs/episode-tests/rl-7-train/episodes-0.jsonl'
    assert rl_page(run.parent)['state'] == 'preparing'
    add(run / 'attempts/attempts.jsonl', kept(f'u1-0-0-{began}', True, 'grasp', 39), kept(f'u1-0-1-{began}', False, 'grasp', 39), kept(f'u1-1-0-{began}', False, 'push', 80), kept(f'u1-1-1-{began}', False, 'push', 80))
    add(run / 'log.jsonl', LOG)
    add(run / 'evaluations.jsonl', dict(update=0, counts={'grasp whole': dict(successes=3, episodes=4)}))
    # The same name from an older run is left out; the new round is known by its number.
    add(server, played('u2-0-0-1798000000', 'succeeded', 'grasp'), played(f'u2-0-0-{began + 400}', 'touched the piece', 'grasp'), played(f'u1-0-0-{began}', 'succeeded', 'grasp'))
    page = rl_page(run.parent)
    step, = page['steps']
    assert page['style'] == 'cycles' and page['state'] == 'practising' and page['groups'] == 2 and page['each'] == 2
    assert [(row['stage'], row['command'], row['pieces']) for row in page['now']['attempts']] == [('touched', 'grasp', 39)]
    assert step['successes'] == dict(grasp=[1, 2], push=[0, 2]) and step['sizes'] == {'under 40': [1, 2], '80 and more': [0, 2]}
    assert step['parts'] == dict(deciding=30., waiting=20., learning=20., lessons=10., rest=20.) and step['verdicts'] == dict(mixed=1, too_hard=1, all_pass=0)
    assert step['stages']['touched'] == 3 and step['change'] is None and step['losses']['corrections']['mask'] == .9 and step['losses']['corrections']['box'] is None
    assert page['tests'][0]['counts']['grasp whole']['successes'] == 3
    add(server, *(played(f'u2-{group}-{each}-{began + 400}', 'succeeded', 'push') for group, each in ((0, 1), (1, 0), (1, 1))))
    assert rl_page(run.parent)['state'] == 'learning'
    json.dumps(rl_page(run.parent), allow_nan=False)


def test_how_far_back_the_tries_start(run):
    began = int(time.time()) - 500
    late = dict(kind='late', late=dict(phase='close', offset_s=-2.))
    add(run / 'attempts/attempts.jsonl', dict(kept(f'u1-0-0-{began}', True, 'grasp', 39), **late, start='rl-1_2-5s'), dict(kept(f'u1-0-1-{began}', False, 'grasp', 80), kind='late', late=dict(phase='approach', offset_s=.034), start='rl-1_rest'),
        dict(kept(f'u1-1-0-{began}', True, 'grasp', 80), **late, start='rl-2'), dict(kept(f'u1-1-1-{began}', True, 'push', 50), **late, start='rl-1_1-5s', before_s=1.), dict(kept(f'u1-2-0-{began}', True, 'place', 50), **late, start='rl-1'))
    add(run / 'log.jsonl', LOG)
    assert rl_page(run.parent)['steps'][0]['way'] == {'all': 1., '80 and more': 1.}  # Without the lengths only whole tasks are known.
    (run / 'rest-seconds.json').write_text('{"rl-1": 4.0, "rl-2": 0.05}')
    step, = rl_page(run.parent)['steps']
    assert step['way'] == {'all': pytest.approx(1.75 / 3), 'under 40': .5, '40 to 79': .25, '80 and more': 1.} and step['by_start'] == dict(rest=[0, 1], later=[4, 4])


def test_the_assistance_of_each_kind_of_task(run):
    began = int(time.time()) - 500

    def far(name, success, before, time_s, **more):
        row = kept(name, success, 'place', 50) | dict(piece_mm=300, goal_mm=300, before_s=before, **more)
        row['outcome']['late_start'] = dict(time_s=time_s, remaining_s=20.534 - time_s)
        return row
    add(run / 'attempts/attempts.jsonl', far(f'u1-0-0-{began}', True, 4.5, .534, kind='whole'), far(f'u1-1-0-{began}', False, 3.5, 1.534, kind='late'))
    add(run / 'log.jsonl', dict(LOG, tasks=dict(level={'place piece far': [3.5, 0, 0], 'grasp': ['rest', 50, 54]}, moved={'place piece far': 'rest -> 3.5 (19 of 64)'})))
    page = rl_page(run.parent)
    far_away, grasp = page['levels']
    assert far_away == dict(name='place piece far', start=3.5, assistance=pytest.approx(.05), won=0, tries=0, moved=dict(update=1, text='rest -> 3.5 (19 of 64)'))
    assert grasp['start'] is None and grasp['assistance'] == 0 and grasp['moved'] is None and [grasp['won'], grasp['tries']] == [50, 54]
    step, = page['steps']
    # The setting the round was played at, not the one it moved to afterwards and not the average of its tries.
    assert step['assistance'] == {'place piece far': 0, 'grasp': 0} and step['categories'] == {'place piece far': [1, 2]}
    add(run / 'log.jsonl', dict(LOG, update=2, tasks=dict(level={'place piece far': [2.5, 0, 0]}, moved={'place piece far': '3.5 -> 2.5 (9 of 64)'})))
    page = rl_page(run.parent)
    assert page['steps'][1]['assistance'] == {'place piece far': pytest.approx(.05)} and page['levels'][0]['assistance'] == pytest.approx(.1)
    (run / 'log.jsonl').write_text('\n'.join((run / 'log.jsonl').read_text().splitlines()[:-1]) + '\n')
    # The round being played: the trainer's own list tells what new tasks are.
    add(run.parents[1] / 'data/collection-logs/episode-tests/rl-7-train/episodes-0.jsonl', played(f'u2-4-0-{began + 400}', 'succeeded', 'new'))
    for update, known in ((1, None), (2, 'place goal far')):
        (run / 'now.json').write_text(json.dumps(dict(update=update, starts={'4': dict(name='new', kind='place goal far', command='place', pieces=61, level=3.5)})))
        page = rl_page(run.parent)
        attempt, = page['now']['attempts']
        assert page['groups'] == (1 if known else 2)
        assert attempt.get('category') == known and attempt.get('pieces') == (61 if known else None)


def test_times_are_compared_on_tries_that_worked_both_times(run):
    began = int(time.time()) - 500
    add(run / 'attempts/attempts.jsonl', kept(f'u1-0-0-{began}', True, 'grasp', 39))

    def test(update, won, seconds, seeds):
        return dict(update=update, counts={'grasp from rest': dict(successes=sum(won), episodes=3, success_s=9.)}, tries={'a': dict(kind='grasp from rest', seeds=seeds, won=won, seconds=seconds)})
    add(run / 'evaluations.jsonl', test(0, [True, True, False], [10., 8., None], [5, 6, 7]), test(25, [True, False, True], [20., None, 7.], [7, 6, 5]))
    before, now = rl_page(run.parent)['tests']
    assert before['paired'] is None and now['paired'] == dict(tries=1, before=10., now=7.) and now['seconds'] == {'grasp from rest': 9.} and 'tries' not in now


def test_a_grpo_run_on_any_play_server_is_found(tmp_path):
    folder, server = tmp_path / 'outputs/grpo-2', tmp_path / 'data/collection-logs/episode-tests/rl-24-rc6'
    (folder / 'attempts').mkdir(parents=True), server.mkdir(parents=True)
    began = int(time.time()) - 500
    add(folder / 'attempts/attempts.jsonl', kept(f'u1-0-0-{began}', True, 'grasp', 39), kept(f'u1-1-0-{began}', False, 'place', 39))
    add(folder / 'log.jsonl', dict(LOG, burst=None))
    add(server / 'episodes-0.jsonl', played(f'u2-0-0-{began + 400}', 'succeeded', 'grasp'))
    page = rl_page(folder.parent)
    assert page['run'] == 'grpo-2' and page['test_every'] == 25 and page['state'] == 'practising' and len(page['now']['attempts']) == 1
    assert page['steps'][0]['lessons'] == 0


def test_a_finished_run_on_the_same_server_is_never_shown(tmp_path, monkeypatch):
    server = tmp_path / 'data/collection-logs/episode-tests/rl-24-rc6'
    server.mkdir(parents=True)
    now = int(time.time())
    for name, began in (('grpo-1', now - 9000), ('grpo-2', now - 500)):
        folder = tmp_path / 'outputs' / name
        (folder / 'attempts').mkdir(parents=True)
        add(folder / 'attempts/attempts.jsonl', kept(f'u1-0-0-{began}', True, 'grasp', 39))
        os.utime(folder / 'attempts/attempts.jsonl', (began, began))
    add(server / 'episodes-0.jsonl', played(f'u2-0-0-{now}', 'succeeded', 'grasp'))
    # The server writes between any two looks at it, so whichever run is looked at last sees the newest time.
    ticks, times = itertools.count(now), rl_cycles_dashboard._times
    monkeypatch.setattr(rl_cycles_dashboard, '_times', lambda path: next(ticks) if path.name == 'episodes-0.jsonl' else times(path))
    original = Path.glob
    for newest_last in (False, True):
        monkeypatch.setattr(Path, 'glob', lambda self, pattern: sorted(original(self, pattern), reverse=not newest_last))
        assert newest_cycles(tmp_path / 'outputs', now)[2] == 'grpo-2'


def test_without_any_run_the_older_page_answers(tmp_path):
    assert rl_page(tmp_path) == {'run': None} and newest_rl(tmp_path, time.time()) is None
