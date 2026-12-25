import json
import time

import pytest

from so101.sft_training_dashboard import sft_training


def validation(step, degrees, same_state=None):
    row = dict(step=step, n_windows=284, action_error=dict(arm_degrees=degrees, by_command=dict(grasp=dict(arm_degrees=degrees - 1))))
    return dict(row, same_state=same_state) if same_state else row


@pytest.fixture
def run(tmp_path):
    """A run of 10 steps that continues one of 100, now at its fourth step."""
    folder = tmp_path / 'outputs/round-2'
    (folder / 'training').mkdir(parents=True)
    steps = [dict(step=step, action_loss=.1, box_loss=.05, gradient_norm=3., step_seconds=2.9) for step in range(99, 101)]
    steps += [dict(step=step, action_loss=.123456789, box_loss=float('nan'), corrections_action_loss=.3, corrections_box_loss=.2, gradient_norm=4., step_seconds=3.) for step in range(101, 105)]
    apart = {'separation': [.4, .4, .5], 'states': 240, 'command grasp': dict(separation=[.1, .2, .3]), 'hovering': dict(separation=[0, 0, 0])}
    log = dict(status='training', steps=steps, run_config=dict(steps=20000, batch_size=32, corrections_batch=16), validation=[validation(50, 9.), validation(100, 3.2, apart), validation(100, 3.1), dict(step=100, score=1)])
    (folder / 'training/sft_training.json').write_text(json.dumps(log))
    (folder / 'prepared.json').write_text(json.dumps(dict(argv=['python', '-m', 'so101.train_entity_sim', '--validation-from', '50', '--stop-at', '100', '--validation-from', '100', '--stop-at', '110'])))
    (folder / 'sync_status.json').write_text(json.dumps(dict(state='running', heartbeat=time.time(), elapsed_seconds=60)))
    return folder


def test_only_this_runs_steps_and_tests_counted_from_its_start(run):
    data = sft_training(run.parent)
    assert (data['run'], data['state'], data['active'], data['first'], data['total'], data['latest']) == ('round-2', 'training', True, 100, 10, True)
    assert [row['step'] for row in data['steps']] == [1, 2, 3, 4]
    assert data['steps'][0] == dict(step=1, action=.12346, box=None, extra_action=.3, extra_box=.2, gradient=4., seconds=3.)
    # The start was scored twice, once without the targets: the later error counts, the targets stay.
    assert data['tests'] == [dict(step=0, degrees=3.1, degrees_by=dict(grasp=2.1), windows=284, follows=.5, follows_by=dict(grasp=.3), states=240)]
    json.dumps(data, allow_nan=False)


def test_a_changed_log_is_read_again(run):
    sft_training(run.parent)
    path = run / 'training/sft_training.json'
    log = json.loads(path.read_text())
    log['steps'].append(dict(log['steps'][-1], step=105))
    log['status'] = 'evaluating'
    path.write_text(json.dumps(log))
    data = sft_training(run.parent)
    assert len(data['steps']) == 5 and data['state'] == 'testing'


@pytest.mark.parametrize('status, state', [(dict(state='completed'), 'finished'), (dict(state='running', heartbeat=1), 'no sign of life')])
def test_a_run_that_ended_stays_visible(run, status, state):
    (run / 'sync_status.json').write_text(json.dumps(status))
    data = sft_training(run.parent)
    assert data['state'] == state and not data['active'] and data['steps']


def test_a_newer_reinforcement_learning_run_goes_first(run):
    other = run.parent / 'rl'
    other.mkdir()
    (other / 'prepared.json').write_text(json.dumps(dict(argv=['python', 'scripts/train_rl.py'])))
    (other / 'sync_status.json').write_text(json.dumps(dict(state='running', heartbeat=time.time() + 5)))
    assert not sft_training(run.parent)['latest']


def test_no_run(tmp_path):
    assert sft_training(tmp_path) == {'run': None}
