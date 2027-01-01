"""Try a running serve_episodes.py without a policy: all slots play at once, and what it costs is told.

usage: try_episode_server.py DATA EXCHANGE STARTS.json OUT.json [--count 24] [--still 0] [--server PID] [--states-engine WHEELS]

Prepares the first COUNT starts of STARTS (``trajectory``, ``late``), then plays each recording's own targets from there, 8 frames at a time, one
episode per slot at any moment. ``--still N``: then N episodes in which the arm holds still, which fail at their time limit and whose states the server keeps
if it was started with STATES=1; with ``--states-engine`` one state from the middle of each is read back and must end exactly as the episode did.
``--server``: process id of the server, for the memory of its processes (private and shared parts told apart).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.episode_client import EpisodeClient
from so101.episodes import Slot
from so101.moments import load, ticks
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory

FRAMES = 8


def memory(server):
    """MB of each process below the server that is its own, and the server's whole."""
    own = lambda pid: sum(int(line.split()[1]) for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines() if line.startswith('Private')) / 1024
    children = Path(f'/proc/{server}/task/{server}/children').read_text().split()
    return dict(server_mb=own(server), each_mb=sorted(own(pid) for pid in children))


def play(client, slots, wanted, targets, keep=False):
    """``wanted``: (episode, start) pairs. Returns the outcomes by episode, the busy times, and the wall seconds."""
    ended, wanted, began = {}, list(wanted), time.time()
    for slot in range(min(slots, len(wanted))):
        client.begin(slot, *wanted.pop(0), keep)
    while client.waiting:
        for slot, info, arrays in client.answers():
            if 'refused' in info:
                raise RuntimeError(info['refused'])
            if 'ended' in info:
                ended[info['ended']['episode']] = info['ended']
            if info.get('episode') is None:
                if wanted:
                    client.begin(slot, *wanted.pop(0), keep)
                continue
            client.act(slot, info['episode'], targets(info['start'], arrays), None)
        time.sleep(.002)
    return ended, time.time() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('data', 'exchange', 'starts', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--count', type=int, default=24); parser.add_argument('--still', type=int, default=0)
    parser.add_argument('--server', type=int); parser.add_argument('--states-engine', type=Path)
    args = parser.parse_args()
    client = EpisodeClient(args.exchange)
    hello = client.hello(); print(hello, flush=True)
    rows = {f's{i}': row for i, row in enumerate(json.loads(args.starts.read_text())[:args.count])}
    recordings = {name: load_trajectory(args.data / 'trajectories' / row['trajectory']) for name, row in rows.items()}
    began, answers = time.time(), {}
    for name, row in rows.items():
        client.add(name, row['trajectory'], row['late'])
    while len(answers) < len(rows):
        answers.update((row['start'], row) for row in client.prepared())
        time.sleep(.1)
    refused = {name: row['refused'] for name, row in answers.items() if 'refused' in row}
    print(f'prepared {len(answers) - len(refused)} of {len(answers)} in {time.time() - began:.0f} s; refused: {refused}', flush=True)

    def recorded(start, arrays):
        player = RecordedPlayer(recordings[start])
        player.seen = round(arrays['time_s'][-1] * 30) + 1
        return player.targets()[:FRAMES + 1]

    ended, wall = play(client, hello['slots'], [(f'{name}-play', name) for name in rows if name not in refused], recorded)
    usage = memory(args.server) if args.server else None
    good = [row for row in ended.values() if 'error' not in row]
    each = [dict(start=row['start'], pieces=answers[row['start']]['pieces'], command=answers[row['start']]['command'], success=row['success'], failure=row['failure'],
                 simulated_s=row['episode_s'], busy_s=row['busy_s'], physics_s=row['physics_s'], wall_s=row['wall_s']) for row in good]
    total = {key: sum(row[key] for row in each) for key in ('simulated_s', 'busy_s', 'wall_s')}
    print(f"played {len(ended)}, {sum(row['success'] for row in each)} succeed, errors {[row['error'] for row in ended.values() if 'error' in row]}; {wall:.0f} s for all")
    print(f"per episode: median {np.median([row['busy_s'] for row in each]):.1f} s busy for {np.median([row['simulated_s'] for row in each]):.1f} s simulated; altogether {total['busy_s'] / total['simulated_s']:.2f} s busy per simulated second")
    if usage:
        print(f"memory: server {usage['server_mb']:.0f} MB, each process its own {np.median(usage['each_mb']):.0f} MB (most {max(usage['each_mb']):.0f})", flush=True)

    checked = []
    if args.still:
        failed, _ = play(client, hello['slots'], [(f'{name}-end', name) for name in [name for name in rows if name not in refused][:args.still]],
                         lambda start, arrays: np.tile(arrays['previous_applied'][-1], (FRAMES + 1, 1)), keep=True)
        print(f"held still: {len(failed)}, failures {sorted({str(row.get('failure') or row.get('error')) for row in failed.values()})}", flush=True)
        if args.states_engine:
            demo_recorder.engine(wheels=args.states_engine)
            arm = planner.Arm(str(args.data / 'robot' / ROBOT))
            for episode, row in failed.items():
                path = args.exchange / 'states' / f'{episode}.states'
                if not path.exists():
                    checked.append((episode, 'no states', bool(row.get('success')))); continue
                kept = ticks(path); tick = kept[len(kept) // 2]
                trial, going = Slot().begin(load(path, arm, tick)), True
                while going:
                    going = trial.run(np.tile(trial.newest(1)['previous_applied'][-1], (FRAMES + 1, 1)))
                with np.load(args.exchange / 'motion' / f'{episode}.npz') as motion:
                    same = np.array_equal(motion['tick_joint_positions_rad'][-1], trial.demo.recorder.q[-1]) and np.array_equal(motion['body_poses_xyz_wxyz'][-1], np.asarray(trial.demo.recorder.observations[-1][-1]))
                checked.append((episode, f'{len(kept)} states, {path.stat().st_size / 1e6:.1f} MB', bool(same and trial.outcome()['progress'] == row['progress'])))
            print('went on from a state in the middle, same end to the last digit:', sum(row[2] for row in checked), 'of', len(checked), checked)
    args.out.write_text(json.dumps(dict(hello=hello, refused=refused, episodes=each, wall_s=wall, memory=usage, states=checked), indent=1))
    client.finish()


if __name__ == '__main__':
    main()
