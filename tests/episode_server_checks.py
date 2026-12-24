"""The episode server as the learner sees it, with real physics on a small pile."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip('scipy')
from recorder_checks import ROBOT, WHEELS, arm  # noqa: F401
from so101.episode_client import EpisodeClient
from so101.policy_trial import RecordedPlayer
from episode_checks import LATE, recordings  # noqa: F401

SCRIPT = Path(__file__).parents[1] / 'scripts/serve_episodes.py'
RUN = '''
import runpy, sys
sys.path.insert(0, {scripts!r})
import collect_trajectories
collect_trajectories.reserved_piles = lambda data: ({reserved!r}, set())  # There is no training view in a test.
sys.argv = {argv!r}
runpy.run_path({script!r}, run_name='__main__')
'''


@pytest.fixture
def serve(recordings, tmp_path):  # noqa: F811
    data, servers = recordings['grasp'].folder.parents[2], []
    for name, target in (('robot', ROBOT.parent), ('engine', WHEELS)):
        if not (data / name).exists():
            (data / name).symlink_to(target)

    def start(mode='training', reserved=(), processes=2, slots=3):
        exchange = tmp_path / f'exchange-{len(servers)}'
        exchange.mkdir()
        argv = [str(SCRIPT), str(data), str(exchange), '--mode', mode, '--processes', str(processes), '--slots', str(slots), '--idle-limit', '300']
        code = RUN.format(scripts=str(SCRIPT.parent), reserved=set(reserved), argv=argv, script=str(SCRIPT))
        environment = {name: value for name, value in os.environ.items() if not name.startswith('LEGOPHYS_')} | dict(PYTHONPATH=str(SCRIPT.parents[1] / 'src'))
        servers.append(subprocess.Popen([sys.executable, '-c', code], env=environment))
        client = EpisodeClient(exchange)
        assert client.hello(120)['slots'] == slots
        return client, servers[-1]

    yield start
    for server in servers:
        server.kill()


def wait(ask, count=1, seconds=180):
    found, deadline = [], time.time() + seconds
    while len(found) < count:
        assert time.time() < deadline, found
        found += ask()
        time.sleep(.01)
    return found


def name(trajectory):
    return f'{trajectory.folder.parent.name}/{trajectory.folder.name}'


def test_slots_play_independent_episodes_and_carry_on_with_the_next(serve, recordings):  # noqa: F811
    client, server = serve()
    for command in ('grasp', 'push', 'place'):
        client.add(command, name(recordings[command]), LATE[command])
    client.add('held-still', name(recordings['grasp']), LATE['grasp'], .5)
    ready = {row['start']: row for row in wait(client.prepared, 4)}
    assert all(row.get('ready') for row in ready.values()), ready
    assert ready['push']['command'] == 'push' and ready['held-still']['limit_s'] == .5

    begins = {row['start']: round(row['late']['time_s'] * 30) for row in ready.values()}
    ended, playing = {}, {}
    for slot, command in enumerate(('grasp', 'push', 'place')):
        client.begin(slot, f'{command}-1', command, keep_motion=command == 'grasp')
        playing[slot] = [command, 0]
    follow = {'grasp-1': ('grasp-2', 'grasp'), 'push-1': ('still-1', 'held-still')}
    deadline = time.time() + 180
    while client.waiting:
        assert time.time() < deadline
        for slot, info, arrays in client.answers():
            if 'ended' in info:
                ended[info['ended']['episode']] = info['ended']
                assert arrays['final_joints'].shape == (1, 6)
            if info.get('episode') is None:
                continue
            assert arrays['joints'].shape == arrays['previous_applied'].shape == (4, 6) and len(arrays['body_poses']) == len(arrays['arm_poses']) == 1
            start, frame = info['start'], round(arrays['time_s'][-1] * 30)
            if frame == begins[start]:  # Its first observation, which is this moment of the recording.
                saved = recordings['grasp' if start == 'held-still' else start]
                np.testing.assert_array_equal(arrays['joints'][-1], saved['joint_positions_rad'][frame])
                np.testing.assert_array_equal(arrays['body_poses'][0], saved['body_poses_xyz_wxyz'][frame])
            if start == 'held-still':
                targets = np.tile(arrays['previous_applied'][-1], (9, 1))
            else:
                player = RecordedPlayer(recordings[start])
                player.seen = frame + 1
                targets = player.targets()[:9]
            client.act(slot, info['episode'], targets, follow.get(info['episode']))
        time.sleep(.002)
    assert set(ended) == {'grasp-1', 'push-1', 'place-1', 'grasp-2', 'still-1'}
    assert all(row.get('success') for key, row in ended.items() if key != 'still-1'), ended
    assert ended['still-1']['failure'] == 'time limit' and ended['still-1']['tail_s'] > 0
    again = {key: ended['grasp-2'][key] for key in ('success', 'measured', 'progress', 'episode_s')}
    assert again == {key: ended['grasp-1'][key] for key in again}  # Episodes from one start repeat exactly.
    with np.load(client.folder / 'motion/grasp-1.npz') as motion:
        assert len(motion['tick_phase']) == len(motion['tick_joint_positions_rad']) - 1

    client.drop('grasp')
    client.begin(0, 'grasp-3', 'held-still')  # The drop is handled by then, and other starts are untouched.
    assert wait(client.answers)[0][1]['episode'] == 'grasp-3'
    deadline = time.time() + 20
    while True:  # Dropping takes effect within a moment.
        client.begin(1, 'grasp-4', 'grasp')
        info = wait(client.answers)[0][1]
        if 'refused' in info:
            break
        client.abandon(1, 'grasp-4')
        assert wait(client.answers)[0][1]['ended']['failure'] == 'abandoned' and time.time() < deadline
    client.finish()
    assert server.wait(30) == 0 and (client.folder / 'STOPPED').read_text() == 'finished'


def test_wrong_requests_are_answered_and_leave_the_running_episode_alone(serve, recordings):  # noqa: F811
    client, _ = serve(processes=1, slots=1)
    client.add('early', name(recordings['grasp']), dict(phase='hold', offset_s=.3))
    client.add('good', name(recordings['grasp']), LATE['grasp'])
    rows = {row['start']: row for row in wait(client.prepared, 2)}
    assert 'AlreadyAchieved' in rows['early']['refused'] and rows['good']['ready']
    client.begin(0, 'one', 'early')
    assert "no start 'early'" in wait(client.answers)[0][1]['refused']
    client.begin(0, 'one', 'good')
    _, info, arrays = wait(client.answers)[0]
    still = np.tile(arrays['joints'][-1], (3, 1))
    client.act(0, 'other', still)
    info = wait(client.answers)[0][1]
    assert 'not running' in info['ended']['error'] and info['episode'] == 'one'
    client.begin(0, 'two', 'good')
    info = wait(client.answers)[0][1]
    assert 'still running' in info['refused'] and info['episode'] == 'one'
    client.act(0, 'one', still * np.nan, ('two', 'good'))
    info = wait(client.answers)[0][1]
    assert 'finite' in info['ended']['error'] and info['episode'] == 'two' and 'success' not in info['ended']


def test_a_process_that_dies_costs_its_episode_only(serve, recordings):  # noqa: F811
    client, server = serve(processes=1, slots=1)
    client.add('good', name(recordings['grasp']), LATE['grasp'])
    assert wait(client.prepared)[0]['ready']
    client.begin(0, 'one', 'good')
    still = np.tile(wait(client.answers)[0][2]['joints'][-1], (3, 1))
    child = int(Path(f'/proc/{server.pid}/task/{server.pid}/children').read_text().split()[0])
    os.kill(child, signal.SIGKILL)
    client.act(0, 'one', still)
    info = wait(client.answers)[0][1]
    assert 'lost' in info['ended']['error'] and info.get('episode') is None
    client.begin(0, 'two', 'good')
    assert wait(client.answers)[0][1]['episode'] == 'two'


@pytest.mark.parametrize('mode, reserved, allowed', (('training', ['pile_0001'], False), ('evaluation', ['pile_0001'], True), ('evaluation', [], False)))
def test_training_and_evaluation_piles_never_mix(serve, recordings, mode, reserved, allowed):  # noqa: F811
    client, _ = serve(mode, reserved, 1, 1)
    client.add('one', name(recordings['grasp']), LATE['grasp'])
    row = wait(client.prepared)[0]
    assert row.get('ready', False) == allowed, json.dumps(row)
    assert allowed or 'pile' in row['refused']
