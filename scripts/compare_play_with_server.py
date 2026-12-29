"""Check that the play page's physics and an episode server give the same attempt: same motion bit for bit, same verdict.

usage: compare_play_with_server.py DATA RECORDING ...

Both start a recording's command from rest and get the recording's own targets. The server is the real
serve_episodes.py, started here in a private folder and ended again.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101.demo_recorder import engine
from so101.episode_client import EpisodeClient
from so101.exchange import load
from so101.play.table import Table
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory


def on_table(table, trajectory):
    command, player = trajectory.command, RecordedPlayer(trajectory)
    table.load(dict(parts=trajectory.pile.part_bytes, poses=trajectory['body_poses_xyz_wxyz'][0], walls=trajectory.static_boxes), exact=True)
    table.begin(command['phrase'], command['target_index'], command['goal_xy'], 60.)
    while True:
        player.observe(table.observation()[1]['since_joints'])
        targets = player.targets()[:16]
        for k in range(15):
            state = table.step(targets[k:k + 2])
            if 'ended' in state:
                return state['ended'], table.motion()


def on_server(client, exchange, name, recording, trajectory):
    phases = trajectory['tick_phase']
    first = str(phases[np.flatnonzero(phases != 'settle')[0]])
    client.add(name, recording, dict(phase=first), 60.)
    while not (answers := client.prepared()):
        time.sleep(.05)
    if not answers[0].get('ready'):
        raise SystemExit(f'{recording}: {answers[0]}')
    player = RecordedPlayer(trajectory)
    client.begin(0, name, name, keep_motion=True)
    while True:
        while not (rows := client.answers()):
            time.sleep(.01)
        _, info, arrays = rows[0]
        if 'ended' in info:
            return info['ended'], load(exchange / 'motion' / f'{name}.npz')[1]
        player.seen = round(arrays['time_s'][-1] * 30) + 1
        client.act(0, name, player.targets()[:16])


def main():
    data, recordings, same = Path(sys.argv[1]), sys.argv[2:], True
    engine(wheels=data / 'engine')
    table = Table(planner.Arm(str(data / 'robot' / ROBOT)))
    with tempfile.TemporaryDirectory() as folder:
        exchange = Path(folder)
        server = subprocess.Popen([sys.executable, str(Path(__file__).with_name('serve_episodes.py')), str(data), folder, '--mode', 'training', '--processes', '1', '--slots', '1'])
        try:
            client = EpisodeClient(exchange)
            client.hello()
            for number, recording in enumerate(recordings):
                trajectory = load_trajectory(data / 'trajectories' / recording)
                ours, motion = on_table(table, trajectory)
                theirs, other = on_server(client, exchange, f'e{number}', recording, trajectory)
                length = len(motion['tick_joint_positions_rad'])
                equal = {key: bool(np.array_equal(motion[key], other[key])) for key in ('tick_joint_positions_rad', 'tick_joint_velocities_rad_s', 'body_poses_xyz_wxyz', 'applied_joint_targets_rad')}
                agree = all(equal.values()) and all(ours[key] == theirs[key] for key in ('success', 'failure', 'measured'))
                same &= agree
                print(json.dumps(dict(recording=recording, command=trajectory.command['phrase'], same=agree, success=[ours['success'], theirs['success']], ticks=length, equal=equal)), flush=True)
            client.finish()
        finally:
            server.terminate()
            server.wait()
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
