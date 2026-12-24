import json
import time

import pytest

from so101.rl_training_dashboard import EpisodeLogs, _verdicts, rl_training

ARGUMENTS = dict(server='/mac/episode-tests/practice', eval_server='/mac/episode-tests/test', command='grasp', updates='4', groups='2', each='2', evaluate_every='2', most_change='0.5', most_error='1.1', front='2.5')


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / 'outputs/grasp-rl-1'
    (folder / 'training').mkdir(parents=True)
    for name in ('practice', 'test'):
        (tmp_path / 'data/collection-logs/episode-tests' / name).mkdir(parents=True)
    (folder / 'prepared.json').write_text(json.dumps(dict(argv=['python', 'scripts/train_rl.py'])))
    alive(folder)
    return folder


def alive(run, state='running', ago=0.):
    (run / 'sync_status.json').write_text(json.dumps(dict(state=state, heartbeat=time.time() - ago, elapsed_seconds=60)))


def add(path, *rows):
    with path.open('a') as file:
        file.writelines(json.dumps(row) + '\n' for row in rows)


def attempt(name, stage, before=2.5, **late):
    return dict(episode=name, success=stage == 'succeeded', furthest=stage, late_start=dict(phase='close', offset_s=-before, joint_offset=[0.] * 6, **late))


def server(run, name):
    return run.parents[1] / 'data/collection-logs/episode-tests' / name / 'episodes-0.jsonl'


def look(run):
    return rl_training(run.parent, EpisodeLogs())


def test_no_run_and_other_trainers_are_not_shown(tmp_path):
    other = tmp_path / 'original-entity-sft-256-k'
    other.mkdir()
    (other / 'prepared.json').write_text(json.dumps(dict(argv=['python', 'scripts/train_live_sft.py'])))
    alive(other)
    assert rl_training(tmp_path) == {'run': None}


def test_a_paused_run_stays_visible(run):
    (run / 'launcher-1').mkdir()
    (run / 'prepared.json').rename(run / 'launcher-1/prepared.json')
    alive(run, 'completed', 500.)
    assert look(run)['state'] == 'finished'


def test_states_follow_a_round(run):
    log, tests = run / 'training/log.jsonl', run / 'training/evaluations.jsonl'
    assert look(run)['state'] == 'loading'
    add(log, dict(started='now', arguments=ARGUMENTS))
    add(server(run, 'test'), attempt('v0-77-0-0', 'succeeded'), attempt('v0-77-0-1', 'touched the piece'))
    found = look(run)
    assert found['state'] == 'testing' and found['testing'] == dict(done=2, successes=1, total=None)
    add(tests, dict(update=0, counts={'grasp whole': dict(successes=1, episodes=2, errors=0)}, sft_error=3.))
    assert look(run)['state'] == 'preparing'
    add(server(run, 'practice'), *(attempt(f'u1-{group}-0-77', 'succeeded') for group in range(2)))
    found = look(run)
    assert found['state'] == 'practising' and len(found['now']['attempts']) == 2 and found['now']['round'] == 1
    add(server(run, 'practice'), *(attempt(f'u1-{group}-1-77', 'never touched the piece') for group in range(2)))
    assert look(run)['state'] == 'learning'
    step = dict(successes=dict(front=[2, 4]), fronts=dict(grasp=2.5), groups=2, mixed=2, change_mean=.2, applied=True, tried=[{}], least_available_gb=dict(collect=20., gradient=14.))
    add(log, dict(step, update=1, learned_s=400.), dict(step, update=2, learned_s=700.))
    found = look(run)
    assert found['state'] == 'testing' and found['testing']['total'] == 2
    assert [row['seconds'] for row in found['steps']] == [400., 300.] and found['steps'][0]['least_memory_gb'] == 14.
    assert found['steps'][0]['stages'] == dict(missed=2, touched=0, lifted=0, succeeded=2, error=0) and found['steps'][1]['stages'] is None
    assert found['steps'][0]['verdicts'] == dict(too_hard=0, mixed=2, all_pass=0) and found['steps'][1]['verdicts'] is None
    add(log, dict(ended='later', why='all updates done'))
    assert look(run)['state'] == 'finished' and look(run)['ended'] == 'all updates done'


def test_problems_are_sorted_by_outcome():
    rows = [dict(group=group, success=success) for group, outcomes in enumerate(([True, True], [False, False], [True, False], [False, None], [None, None])) for success in outcomes]
    assert _verdicts(rows) == dict(too_hard=2, mixed=1, all_pass=1)  # An error is no outcome.


def test_a_silent_trainer_is_not_called_running(run):
    alive(run, ago=1000.)
    assert look(run)['state'] == 'no sign of life' and look(run)['now'] is None
    alive(run, state='error')
    assert look(run)['state'] == 'error'


def test_a_round_played_again_counts_once_and_infinity_is_left_out(run):
    add(run / 'training/log.jsonl', dict(started='now', arguments=ARGUMENTS), dict(started='again', arguments=dict(ARGUMENTS, server='/mac/episode-tests/second')))
    add(server(run, 'practice'), *(attempt(f'u1-0-{i}-70', 'succeeded') for i in range(2)))
    server(run, 'second').parent.mkdir()
    add(server(run, 'second'), attempt('u1-0-0-90', 'touched the piece'))
    add(run / 'training/log.jsonl', dict(update=1, learned_s=5., change_mean=float('inf')))
    step = look(run)['steps'][0]
    assert step['stages']['touched'] == 1 and step['stages']['succeeded'] == 0 and step['change'] is None
    json.dumps(look(run), allow_nan=False)


def test_logs_are_read_on_from_where_they_were(tmp_path):
    logs, path = EpisodeLogs(), tmp_path / 'episodes-0.jsonl'
    add(path, attempt('u1-0-0-7', 'succeeded', before=2.), dict(episode='u1-0-1-7', success=False, furthest='touched the piece', late_start=dict(phase='approach', offset_s=0.)))
    with path.open('a') as file:
        file.write('{"episode": "u1-1-')
    first, whole = logs.attempts(tmp_path)
    assert first['before_s'] == 2. and whole['before_s'] is None and not first['beside']
    with path.open('a') as file:
        file.write('0-7", "success": null}\n')
    assert [row['stage'] for row in logs.attempts(tmp_path)] == ['succeeded', 'touched', 'error']
