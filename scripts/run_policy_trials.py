"""Policy side of a trial: renders the wrist image, runs the weights and sends joint targets to serve_policy_trials.py.

usage: run_policy_trials.py DATA EXCHANGE OUTPUT (--weights FOLDER | --recorded) [--ids ID ...] [--each 5] [--execute 15] [--seed 0]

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
from so101.policy_trial import RecordedPlayer
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('exchange', type=Path)
    parser.add_argument('output', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights', type=Path)
    source.add_argument('--recorded', action='store_true')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--each', type=int, default=5)
    parser.add_argument('--execute', type=int, default=15)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit-s', type=float, help='simulated seconds per trial; default 1.5 times the recording')
    args = parser.parse_args()
    if not 1 <= args.execute < 50:
        parser.error('--execute must be between 1 and 49')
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
    chosen = [(ident, trajectory) for ident, trajectory in chosen if ident not in done]
    if mixed := different_engines(chosen):
        raise SystemExit('one server runs one engine build with one set of settings, but these recordings need several. '
                         'Give each group its own server, exchange folder and --ids:\n' + '\n'.join(mixed))
    loaded = None
    if args.weights:
        from so101.control_model.live_policy import LivePolicy
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        loaded = load_entity_checkpoint(args.weights, 'mps')
        loaded[0].eval()
    args.output.mkdir(parents=True, exist_ok=True)
    receive(args.exchange, 'ready')
    try:
        for ident, trajectory in chosen:
            begin, thinking = time.time(), []
            player = RecordedPlayer(trajectory) if loaded is None else LivePolicy(loaded, trajectory, seed=args.seed)
            send(args.exchange, 'start', dict(trajectory=f"{trajectory.doc['pile_id']}/{trajectory.doc['trajectory_id']}", limit_s=args.limit_s))
            step = 0
            while True:
                name = next_message(args.exchange, f'seen-{step}', 'result')
                info, arrays = receive(args.exchange, name)
                if name == 'result':
                    break
                started = time.time()
                player.observe(**arrays)
                targets = player.targets()[:args.execute + 1]
                thinking.append(time.time() - started)
                send(args.exchange, f'targets-{step}', targets=targets)
                step += 1
            if arrays:
                np.savez_compressed(args.output / f'{ident}.npz', **arrays)
            row = dict(id=ident, command=trajectory.command['phrase'], pieces=len(trajectory.parts), decisions=step, **info,
                       seconds=round(time.time() - begin), seconds_per_decision=float(np.median(thinking)) if thinking else None,
                       source='recorded targets' if loaded is None else str(args.weights))
            with results.open('a') as file:
                file.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        send(args.exchange, 'start', dict(finish=True))
    except BaseException:
        (args.exchange / 'STOP').touch()  # Don't leave the physics side waiting.
        raise


def different_engines(chosen):
    """One line per engine build and settings when the recordings need more than one, else nothing."""
    groups = {}
    for ident, trajectory in chosen:
        engine = trajectory.doc['engine']
        groups.setdefault((engine['native_sha256'], json.dumps(engine['settings'], sort_keys=True)), []).append(ident)
    return [f'build {build[:12]} {settings}: {" ".join(idents)}' for (build, settings), idents in groups.items()] if len(groups) > 1 else []


def next_message(folder, *names, timeout=7200.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for name in names:
            if (folder / f'{name}.npz').exists():
                return name
        time.sleep(.01)
    raise TimeoutError(f'none of {names} within {timeout:.0f} s')


if __name__ == '__main__':
    sys.exit(main())
