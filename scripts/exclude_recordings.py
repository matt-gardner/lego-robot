"""Keep listed recordings out of training, or let them back in. The motion is never touched.

usage: exclude_recordings.py DATA LIST REASON [--undo] [--dry-run]

LIST has one pile_NNNN/traj_... per line; anything after a space is ignored. REASON is stored in each recording's
``sft_exclusion``. Recordings already excluded for another reason keep it. --undo clears only this exact reason.
A published SFT view is unaffected: its publisher has to drop the recordings.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path


def mark(path, reason, undo=False, dry_run=False):
    """Set or clear one recording's exclusion. Returns what happened."""
    text = path.read_text()
    doc = json.loads(text)
    before, after = (reason, None) if undo else (None, reason)
    if doc['sft_exclusion'] == after:
        return 'already done'
    if doc['sft_exclusion'] != before:
        return 'left alone: ' + str(doc['sft_exclusion'])
    old, new = (f'\n "sft_exclusion": {json.dumps(value)}' for value in (before, after))
    if text.count(old) != 1:
        raise ValueError(f'unexpected layout: {path}')
    if not dry_run:
        partial = path.with_suffix('.partial')
        partial.write_text(text.replace(old, new))
        os.replace(partial, path)
    return 'cleared' if undo else 'excluded'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('list', type=Path)
    parser.add_argument('reason')
    parser.add_argument('--undo', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    names = [line.split()[0] for line in args.list.read_text().splitlines() if line.strip() and not line.startswith('#')]
    paths = [args.data / 'trajectories' / name / 'trajectory.json' for name in names]
    if missing := [str(path) for path in paths if not path.is_file()]:
        raise SystemExit(f'no such recordings: {missing[:5]}')
    print(dict(Counter(mark(path, args.reason, args.undo, args.dry_run) for path in paths)))


if __name__ == '__main__':
    main()
