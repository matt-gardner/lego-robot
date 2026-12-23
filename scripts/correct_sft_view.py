"""Remove recordings from the SFT view, or open or close its validation set. Only between runs.

usage: correct_sft_view.py DATA [--remove FILE] [--retire PILE ... | --retire all] [--validation {open,close}] [--dry-run]

FILE names one ``pile_NNNN/traj_<id>`` at the start of each line; the rest of a line, and lines
starting with ``#``, are ignored. The
recordings themselves stay on disk. The pile of a removed validation recording stays
reserved, so nothing recorded on it can enter training. ``publish_sft_view.py`` adds
every eligible recording it lacks: a removed training recording stays out only if its
own exclusion mark or the outcome check refuses it, and this script insists on that.

A running trainer cannot lose recordings or change its validation set, so this refuses
to work beside one. Continue a stopped run with ``stage_rolling_continuation.py
--new-evaluation``. Stop ``publish_sft_view.py`` first; both hold the same lock.
"""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess

from so101 import outcome_check
from so101.sft_view import SftView, current, next_validation_piles, publish, reserve_validation, retire_validation
from so101.trajectory_data import load_trajectory


def remove(report, trajectories, names):
    """Take ``names`` out of ``report``. Returns how many left each split, by command."""
    rows = {row['trajectory']: (rid, row) for rid, row in report['recordings'].items()}
    if unknown := sorted(set(names) - set(rows)):
        raise ValueError(f'not in the view: {unknown}')
    held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
    reserved = {entry['pile_sha256'] for entry in report['reserved_entries']}
    counts = Counter()
    for name in sorted(set(names)):
        rid, row = rows[name]
        if name in held:
            if row['pile_sha256'] not in reserved:
                reserved.add(row['pile_sha256'])
                report['reserved_entries'].append(dict(pile_sha256=row['pile_sha256'], prefix_sha256=None, recording_sha256=row['recording_sha256'], seed=None))
        else:
            recording = load_trajectory(trajectories / name)
            if recording.doc['success'] is True and not recording.doc['sft_exclusion'] and not outcome_check.problem(recording):
                raise ValueError(f'the publisher would add {name} again; mark it excluded first')
        counts['validation' if name in held else 'training', row['command']] += 1
        del report['recordings'][rid]
    gone = {key for key, spec in report['segments'].items() if spec['trajectory'] in set(names)}
    report['segments'] = {key: spec for key, spec in report['segments'].items() if key not in gone}
    for split in ('train_segments', 'validation_segments'):
        report[split] = [key for key in report[split] if key not in gone]
    report['summary'].update(train_segments=len(report['train_segments']), validation_segments=len(report['validation_segments']),
                             recordings=len(report['recordings']))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('--remove', type=Path, help='File naming the recordings to remove')
    parser.add_argument('--validation', choices=('open', 'close'), help='Whether new recordings on reserved validation piles may join')
    parser.add_argument('--retire', nargs='+', metavar='PILE',
                        help="Turn these validation piles, or 'all' present ones, into training piles for good. Comes before --validation open, which takes in the next set")
    parser.add_argument('--dry-run', action='store_true', help='Print the changes, publish nothing')
    args = parser.parse_args()
    store = args.data.absolute() / 'sft'
    with (store / '.publish.lock').open('a') as lock:
        if not args.dry_run:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any(' -m so101.train_entity_sim ' in line for line in subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines()):
                raise SystemExit('a trainer is running')
        report = SftView(store / 'revisions' / current(store)).report
        del report['successful_episodes']
        if args.remove:
            names = [line.split()[0] for line in args.remove.read_text().splitlines() if line.strip() and not line.startswith('#')]
            for (split, command), count in sorted(remove(report, args.data.absolute() / 'trajectories', names).items()):
                print(f'removed {count} {command} from {split}')
        if args.retire:
            present = report.get('validation_piles', {})
            names = list(present) if args.retire == ['all'] else args.retire
            print(f'retired {len(names)} validation piles into training:', dict(retire_validation(report, names)))
        if args.validation:
            report['validation_closed'] = args.validation == 'close'
            if args.validation == 'open' and (coming := next_validation_piles(store)):
                reserve_validation(report, {name: sha for name, sha in coming.items() if name not in report.get('validation_piles', {})})
                print('reserved piles taken in:', *sorted(coming))
        held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
        print('validation', dict(Counter(row['command'] for row in report['recordings'].values() if row['trajectory'] in held)),
              'closed' if report.get('validation_closed') else 'open', '| recordings', json.dumps(report['summary']['recordings']))
        if not args.dry_run:
            print('revision', publish(store, report).revision)
            if args.validation == 'open':
                (store / 'next_validation_piles.json').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
