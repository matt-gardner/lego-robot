"""Policy side of closed-loop trials: renders the wrist image, runs the weights and sends joint targets to the physics servers.

usage: run_policy_trials.py DATA OUTPUT SERVER [SERVER ...] (--weights FOLDER | --recorded | --still) [--start COMMAND:PHASE:SECONDS[:WHICH] ...] [--ids ID ...] [--each 5] [--execute 15] [--seed 0]

Each SERVER is the exchange folder of one serve_policy_trials.py. One process with one model answers all of them;
a server may appear later, and takes the next start from one queue, the longest first. Decisions are seeded by
trial, so neither the number of servers nor the order of answers matters. A repeated trial is still not identical:
the renderer varies by a grey level in under 0.1% of the image, which moves targets by about 0.1 degrees on average.

Without --ids it takes the same validation recordings as replay_recordings.py. Only their start is used: the
policy sees the wrist image, its recent joint states and the box of the piece and goal, as in training, and
chooses 50 targets, of which the first --execute are carried out before it looks again. --recorded sends the
recording's own targets instead, to test everything except the policy. OUTPUT gets results.jsonl, one line per
trial, and a file per trial with what happened. Finished trials are skipped. Nothing here may enter training.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from so101.exchange import receive, send
from so101.policy_trial import RecordedPlayer, StillPlayer
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory

SILENCE = 7200.  # Seconds without an answer before a server counts as lost; one hard step can take many minutes.


class Server:
    """One physics process: not there yet, free, busy with a trial, or done."""

    def __init__(self, folder):
        self.folder, self.state, self.trial, self.heard = Path(folder), 'expected', None, time.monotonic()

    def waiting(self, name):
        return (self.folder / f'{name}.npz').exists()


def serve(queue, folders, make_player, save, limit_s=None, silence=SILENCE, poll=.01, stay=False):
    """Run every (ident, trajectory) or (ident, trajectory, late start) of ``queue`` on whichever server is free, and pass each outcome to ``save``."""
    queue, servers = list(queue), [Server(folder) for folder in folders]
    begun = time.monotonic()
    try:
        while queue or any(server.state == 'busy' for server in servers):
            quiet = True
            for server in servers:
                if server.state == 'expected' and server.waiting('ready'):
                    receive(server.folder, 'ready')
                    server.state = 'free'
                if server.state == 'free' and queue:
                    ident, trajectory, *late = queue.pop(0)
                    server.state, server.heard, quiet = 'busy', time.monotonic(), False
                    server.trial = dict(ident=ident, trajectory=trajectory, player=make_player(trajectory), step=0, begun=time.time(), thinking=[])
                    send(server.folder, 'start', dict(trajectory=f"{trajectory.doc['pile_id']}/{trajectory.doc['trajectory_id']}", limit_s=limit_s, **(dict(late=late[0]) if late else {})))
                elif server.state == 'busy':
                    trial = server.trial
                    if server.waiting('result'):
                        info, arrays = receive(server.folder, 'result')
                        save(trial, info, arrays)
                        server.state, server.trial, quiet = 'free', None, False
                    elif server.waiting(f"seen-{trial['step']}"):
                        _, arrays = receive(server.folder, f"seen-{trial['step']}")
                        started = time.time()
                        trial['player'].observe(**arrays)
                        targets = trial['player'].targets()
                        trial['thinking'].append(time.time() - started)
                        send(server.folder, f"targets-{trial['step']}", targets=targets)
                        trial['step'] += 1
                        server.heard, quiet = time.monotonic(), False
                    elif time.monotonic() - server.heard > silence:
                        save(trial, dict(error=f'no answer from {server.folder.name} for {silence:.0f} s'), {})
                        server.state, server.trial = 'lost', None
            alive = [server for server in servers if server.state != 'lost']
            if queue and not alive:
                raise RuntimeError(f'every server is lost; {len(queue)} starts are left')
            if queue and all(server.state == 'expected' for server in alive) and time.monotonic() - begun > silence:
                raise TimeoutError('no server appeared')
            if quiet:
                time.sleep(poll)
        for server in servers:  # One that appears later finds this too.
            if stay and server.state == 'free':
                send(server.folder, 'ready')  # In the server's place, for whoever runs next.
            elif not stay and server.state in ('free', 'expected'):
                send(server.folder, 'start', dict(finish=True))
    except BaseException:
        for server in servers:  # This side is gone, so nobody should wait for it.
            (server.folder / 'STOP').touch()
        raise


class Player:
    """Limits what is sent to what will be carried out."""

    def __init__(self, inner, execute):
        self.observe, self.inner, self.execute = inner.observe, inner, execute

    def targets(self):
        return self.inner.targets()[:self.execute + 1]


def late_start(text):
    """``grasp:close:-0.3`` or, to name which time the phase begins, ``push:push:0:-1``, as (command, late start)."""
    command, phase, offset, *occurrence = text.split(':')
    if command not in ('view', 'grasp', 'place', 'push') or not phase or len(occurrence) > 1:
        raise ValueError(text)
    return command, dict(phase=phase, offset_s=float(offset), occurrence=int(occurrence[0]) if occurrence else 0)


def at_starts(chosen, starts):
    """Every recording once per start of its command, with the start in the name. Without starts, the recordings themselves."""
    if not starts:
        return chosen
    return [(f"{ident}@{late['phase']}{late['offset_s']:+g}" + (f"#{late['occurrence']}" if late['occurrence'] else ''), trajectory, late)
            for ident, trajectory in chosen for command, late in starts if command == trajectory.command['phrase']]


def listed_starts(chosen, path):
    """The starts in a file of JSON lines with ``recording``, ``name`` and ``late``, for those of the recordings it mentions."""
    known, rows = dict(chosen), [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    queue = [(f"{row['recording']}@{row['name']}", known[row['recording']], row['late']) for row in rows if row['recording'] in known]
    if len({ident for ident, *_ in queue}) != len(queue):
        raise ValueError(f'{path} names a start twice')
    return queue


def different_engines(chosen):
    """One line per engine build and settings when the recordings need more than one, else nothing."""
    groups = {}
    for ident, trajectory, *_ in chosen:
        engine = trajectory.doc['engine']
        groups.setdefault((engine['native_sha256'], json.dumps(engine['settings'], sort_keys=True)), []).append(ident)
    return [f'build {build[:12]} {settings}: {" ".join(idents)}' for (build, settings), idents in groups.items()] if len(groups) > 1 else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('servers', type=Path, nargs='+')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights', type=Path)
    source.add_argument('--recorded', action='store_true')
    source.add_argument('--still', action='store_true', help='hold the target the start ends with, to see what succeeds without doing anything')
    parser.add_argument('--start', type=late_start, action='append', metavar='COMMAND:PHASE:SECONDS[:WHICH]',
                        help='let the recording run up to this many seconds after a phase begins (negative: before) and hand over there; repeat for more starts')
    parser.add_argument('--starts', type=Path, help='instead of --start: JSON lines with recording, name and late, such as an own joint_offset for each')
    parser.add_argument('--stay', action='store_true', help='leave the servers waiting for another run instead of ending them')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--each', type=int, default=5)
    parser.add_argument('--execute', type=int, default=15)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit-s', type=float, help='simulated seconds per trial; default 1.5 times the recording')
    args = parser.parse_args()
    if not 1 <= args.execute < 50:
        parser.error('--execute must be between 1 and 49')
    if len({folder.resolve() for folder in args.servers}) != len(args.servers):
        parser.error('every server needs its own folder')
    report = SftView(args.data / 'sft/revisions' / current(args.data / 'sft')).report
    held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
    recordings = [(ident, load_trajectory(args.data / 'trajectories' / row['trajectory'])) for ident, row in sorted(report['recordings'].items())
                  if row['trajectory'] in held and (not args.ids or ident in args.ids)]
    recordings = [(ident, t) for ident, t in recordings if (t.doc.get('engine') or {}).get('settings')]
    if args.ids:
        if missing := set(args.ids) - {ident for ident, _ in recordings}:
            raise SystemExit(f'not validation recordings of the pinned engine: {sorted(missing)}')
        chosen = recordings
    else:
        from replay_recordings import choose
        chosen = choose(recordings, args.each)
    results = args.output / 'results.jsonl'
    done = {json.loads(line)['id'] for line in results.read_text().splitlines()} if results.exists() else set()
    queue = listed_starts(chosen, args.starts) if args.starts else at_starts(chosen, args.start)
    chosen = [item for item in queue if item[0] not in done]
    if mixed := different_engines(chosen):
        raise SystemExit('one server runs one engine build with one set of settings, but these recordings need several. '
                         'Give each group its own servers and --ids:\n' + '\n'.join(mixed))
    # Contacts dominate the cost, so long motions in big piles come first.
    chosen.sort(key=lambda item: (-len(item[1]['tick_phase']) * len(item[1].parts) ** 2, item[0]))
    loaded = None
    if args.weights:
        from so101.control_model.live_policy import LivePolicy
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        loaded = load_entity_checkpoint(args.weights, 'mps')
        loaded[0].eval()
    args.output.mkdir(parents=True, exist_ok=True)

    def make_player(trajectory):
        return Player(StillPlayer() if args.still else RecordedPlayer(trajectory) if loaded is None else LivePolicy(loaded, trajectory, seed=args.seed), args.execute)

    def save(trial, info, arrays):
        if arrays:
            np.savez_compressed(args.output / f"{trial['ident']}.npz", **arrays)
        thinking = trial['thinking']
        row = dict(id=trial['ident'], command=trial['trajectory'].command['phrase'], pieces=len(trial['trajectory'].parts), decisions=trial['step'], **info,
                   seconds=round(time.time() - trial['begun']), seconds_per_decision=float(np.median(thinking)) if thinking else None,
                   source='holding still' if args.still else 'recorded targets' if loaded is None else str(args.weights))
        with results.open('a') as file:
            file.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)

    serve(chosen, args.servers, make_player, save, args.limit_s, stay=args.stay)


if __name__ == '__main__':
    sys.exit(main())
