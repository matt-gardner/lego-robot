"""Stands in for the learner: plays recorded targets on running episode servers and counts episodes.

usage: drive_episodes.py DATA STARTS.json EXCHANGE [EXCHANGE ...] [--seconds 300] [--frames 8] [--decision-ms 100] [--still .5] [--go FILE]

STARTS.json lists [recording, late start] pairs. Each server gets every start. An episode follows the recording's
targets, which succeeds and ends early, or with chance ``--still`` holds still, which usually runs into its time limit:
a policy that learns lies in between. Answers are collected and requests sent like a batching policy would, every
``--decision-ms``. Counting begins when all starts are answered and GO exists, if given.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from so101.episode_client import EpisodeClient
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('starts', type=Path)
    parser.add_argument('exchanges', type=Path, nargs='+')
    parser.add_argument('--seconds', type=float, default=300.)
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--decision-ms', type=float, default=100.)
    parser.add_argument('--still', type=float, default=.5)
    parser.add_argument('--ready', type=Path)
    parser.add_argument('--go', type=Path)
    parser.add_argument('--keep', action='store_true', help='leave the servers running')
    args = parser.parse_args()
    rng, clients, slots, ready, players, commands = random.Random(0), [], [], defaultdict(list), {}, {}
    wanted = json.loads(args.starts.read_text())
    for i, (recording, _) in enumerate(wanted):
        players[f's{i}'] = RecordedPlayer(load_trajectory(args.data / 'trajectories' / recording))
    for exchange in args.exchanges:
        client = EpisodeClient(exchange)
        hello = client.hello()
        slots += [(len(clients), slot) for slot in range(hello['slots'])]
        clients.append(client)
        for i, (recording, late) in enumerate(wanted):
            client.add(f's{i}', recording, late)
        print(exchange, hello, flush=True)
    answered = 0
    while answered < len(wanted) * len(clients):
        for number, client in enumerate(clients):
            for row in client.prepared():
                answered += 1
                if row.get('ready'):
                    ready[number].append(row['start'])
                    commands[row['start']] = row['command']
                print(json.dumps({key: row.get(key) for key in ('start', 'command', 'pieces', 'ready', 'refused', 'prepare_s')}), flush=True)
        time.sleep(.05)
    if args.ready:
        args.ready.touch()
    while args.go and not args.go.exists():
        time.sleep(.2)

    count, players_of, ended, waits, asked, simulated = 0, {}, [], [], {}, 0.

    def fresh(number):
        nonlocal count
        count += 1
        start = rng.choice(ready[number])
        players_of[f'e{count}'] = start, rng.random() < args.still
        return f'e{count}', start

    for number, slot in slots:
        clients[number].begin(slot, *fresh(number))
        asked[number, slot] = time.perf_counter()
    following = {}
    began = turn = time.perf_counter()
    while time.perf_counter() - began < args.seconds:
        batch = [(number, *row) for number, client in enumerate(clients) for row in client.answers()]
        now = time.perf_counter()
        for number, slot, info, arrays in batch:
            waits.append((now - asked[number, slot], *(info['server'][key] for key in ('queued_s', 'stepping_s', 'handling_s'))))
            if 'refused' in info:
                raise RuntimeError(info['refused'])
            if 'ended' in info:
                ended.append(dict(info['ended'], still=players_of[info['ended']['episode']][1], command=commands[info['ended'].get('start') or players_of[info['ended']['episode']][0]]))
            start, still = players_of[info['episode']]
            if still:
                targets = np.tile(following.setdefault(info['episode'], arrays['previous_applied'][-1]), (args.frames + 1, 1))
            else:
                player = players[start]
                player.seen = round(arrays['time_s'][-1] * 30) + 1
                targets = player.targets()[:args.frames + 1]
            clients[number].act(slot, info['episode'], targets, fresh(number))
            asked[number, slot] = time.perf_counter()
        turn += args.decision_ms / 1e3
        time.sleep(max(0., turn - time.perf_counter()))
        turn = max(turn, time.perf_counter())
    wall = time.perf_counter() - began
    errors = [row for row in ended if 'error' in row]
    good = [row for row in ended if 'error' not in row]
    print(f'{len(slots)} slots, {wall:.0f} s: {len(good)} episodes, {3600 * len(good) / wall:.0f} an hour, {len(errors)} errors {[row["error"] for row in errors[:3]]}; '
          f'simulated {sum(row["episode_s"] for row in good) / wall:.2f} s a second in finished episodes', flush=True)
    whole, queued, stepping, handling = np.asarray(waits).T * 1e3
    for name, part in (('whole answer', whole), ('stepping physics', stepping), ('other handling', handling - stepping), ('queued behind other slots', queued),
                       ('folder and the learner\'s own rhythm', whole - queued - handling)):
        print(f'  {name}: median {np.median(part):.0f} ms, mean {part.mean():.0f}, 90% below {np.percentile(part, 90):.0f}')
    for command in sorted({row['command'] for row in good}):
        for still in (False, True):
            mine = [row for row in good if row['command'] == command and row['still'] == still]
            if mine:
                print(f"  {command} {'still' if still else 'recorded'}: {len(mine)} episodes, {sum(row['success'] for row in mine)} succeeded {dict(Counter(row['failure'] for row in mine))}, "
                      f"physics {np.mean([row['physics_s'] for row in mine]):.1f} s, busy {np.mean([row['busy_s'] for row in mine]):.1f} s, wall {np.mean([row['wall_s'] for row in mine]):.1f} s, tail {np.mean([row['tail_s'] for row in mine]):.1f} s")
    if not args.keep:
        for client in clients:
            client.finish()


if __name__ == '__main__':
    sys.exit(main())
