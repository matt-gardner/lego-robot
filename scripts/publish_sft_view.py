"""Add new recordings to the SFT view, after rendering each one as training would.

usage: publish_sft_view.py DATA [--watch] [--every SECONDS] [--dry-run]

This is the only publisher, and it needs the Mac's Metal renderer. It lists
recordings the current view lacks, checks from the saved motion that each did
what it was told, sends one real window of each through the training render
worker, and publishes a revision with those that passed both. A running trainer
adopts it by itself.

A recording that fails stays out and is reported by name and error on stdout, in
the view's excluded summary and in data/sft/render_failures.json. It is tried
again on every run, so a repair needs no other step. Exit status 1 means at
least one recording failed.
"""
import argparse
from collections import Counter
import copy
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

from so101 import outcome_check
from so101.cloud_checkpoint import atomic_json
from so101.sft_view import WAITING, SftView, add_new, current, normalization_warnings, publish, training_joints
from so101.trajectory_data import load_trajectory


def middle_window(view, name):
    """The render request for one real window of this recording."""
    recording = view.report['recordings'][name]
    key = next(k for k in view.report['segments'] if view.report['segments'][k]['trajectory'] == recording['trajectory'])
    offsets = view.report['segments'][key]['offsets']
    offset = offsets[len(offsets) // 2]
    episode, rows = view.segment(key)
    window = rows[offset:offset + 51]
    return dict(source=key, episode={k: episode[k] for k in ('recording_id', 'recording_sha256', 'target', 'task', 'dense_recording', 'frames_sha256')},
                pile_sha256=recording['pile_sha256'], offset=offset, frames=[r['source_frame'] for r in window],
                ticks=[r['tick'] for r in window], roles=window[0]['command_roles'])


def _render(root, names, results):
    """In a child process, so the renderer's GPU memory is returned afterwards."""
    from so101.control_model.dense_render_owner import Owner
    from so101.wrist_renderer import wrist_renderer

    view, owner, failures = SftView(root), Owner(root, validation=True), {}
    for name in names:
        try:
            result = owner(middle_window(view, name))
            if result['rgb'].std() == 0:
                raise ValueError('rendered image is one flat colour')
        except Exception as error:  # Any failure here would have stopped the trainer.
            failures[name] = f'{type(error).__name__}: {error}'
            wrist_renderer().pile = None
            owner = Owner(root, validation=True)
    owner.close()
    results.put(failures)


def render(root, names):
    context = mp.get_context('spawn')
    results = context.SimpleQueue()
    process = context.Process(target=_render, args=(root, names, results))
    process.start()
    process.join()
    if process.exitcode or results.empty():
        raise RuntimeError(f'render check process ended with status {process.exitcode}; nothing was published')
    return results.get()


def refuse(report, trajectories, names):
    """Reasons, by recording ID, why the saved motion does not carry out the command, whatever its success flag says."""
    refused = {}
    for name in names:
        try:
            if why := outcome_check.problem(load_trajectory(trajectories / report['recordings'][name]['trajectory'])):
                refused[name] = f'outcome check failed: {why}'
        except Exception as error:  # One unreadable recording must not keep the others out.
            refused[name] = f'outcome check could not run: {type(error).__name__}: {error}'
    return refused


def validation_counts(report):
    """Recordings per command on the reserved validation piles."""
    piles = set(report.get('validation_piles', {}).values())
    return dict(Counter(row['command'] for row in report['recordings'].values() if row['pile_sha256'] in piles))


def update(data, dry_run=False, hold=(), only=None):
    """Returns the failures by recording ID. New recordings of the commands in ``hold``, or outside ``only``, stay out and are only counted."""
    store = data / 'sft'
    report = SftView(store / 'revisions' / current(store)).report
    del report['successful_episodes']
    known, candidate = set(report['recordings']), copy.deepcopy(report)
    skipped = add_new(candidate, data / 'trajectories')
    new = sorted(set(candidate['recordings']) - known)
    rows = candidate['recordings']
    held = {name: 'held back for now' for name in new if rows[name]['command'] in hold or (only is not None and rows[name]['trajectory'] not in only)}
    holding = dict(Counter(rows[name]['command'] for name in held))
    failures = refuse(candidate, data / 'trajectories', [name for name in new if name not in held])
    if failures or held:
        new = [name for name in new if name not in failures and name not in held]
        good = {candidate['recordings'][name]['recording_sha256'] for name in new}
        candidate = copy.deepcopy(report)
        skipped = add_new(candidate, data / 'trajectories', failed={**failures, **held}, only=good)
    if new:
        # The statistics stay fixed for a run; say so when the data has moved away from them.
        warnings = normalization_warnings(candidate['normalization'], training_joints(candidate, data / 'trajectories'))
        candidate['normalization_warnings'] = report['normalization_warnings'] = warnings
        view = publish(store, candidate, activate=False)
        try:
            unrendered = {name: f'render failed: {error}' for name, error in render(view.root, new).items()}
        except BaseException:
            shutil.rmtree(view.root)
            raise
        failures.update(unrendered)
        if unrendered or dry_run:
            shutil.rmtree(view.root)  # This revision will never be published.
        if unrendered:
            # A recording saved since the first scan has not been rendered; it waits for the next run.
            rendered = {candidate['recordings'][name]['recording_sha256'] for name in new}
            candidate = report
            skipped = add_new(candidate, data / 'trajectories', failed={**failures, **held}, only=rendered)
    added = len(candidate['recordings']) - len(known)
    if added and not dry_run:
        publish(store, candidate)
    if not dry_run:
        atomic_json(store / 'render_failures.json', dict(checked_at=time.time(), revision=current(store), failures=failures))
    print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), new=len(new), added=added, held_back=holding, render_failures=failures, published=bool(added and not dry_run),
                          revision=current(store), recordings=len(candidate['recordings']), new_validation=validation_counts(candidate),
                          waiting_validation=dict(Counter(why.split(': ')[1] for why in skipped.values() if why.startswith(WAITING))),
                          normalization_warnings=candidate.get('normalization_warnings', []), excluded=candidate['summary']['excluded'] if added else None,
                          not_in_sft=len(skipped))), flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('--watch', action='store_true', help='Repeat until stopped')
    parser.add_argument('--every', type=float, default=1800, help='Seconds between checks with --watch')
    parser.add_argument('--hold', nargs='+', default=(), choices=('view', 'grasp', 'place', 'push'), help='Keep new recordings of these commands out and count them')
    parser.add_argument('--only', nargs='+', help='Consider only these recordings, pile_NNNN/traj_<id>; count the others')
    parser.add_argument('--dry-run', action='store_true', help='Render and report, publish nothing')
    args = parser.parse_args()
    args.data = args.data.absolute()
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    os.environ.setdefault('SO101_LDRAW_SOURCE', str(args.data / 'catalog/source'))
    with (args.data / 'sft/.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            failures = update(args.data, args.dry_run, args.hold, args.only)
            if not args.watch:
                return bool(failures)
            time.sleep(args.every)


if __name__ == '__main__':
    sys.exit(main())
