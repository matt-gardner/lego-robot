"""Recompute the state and action statistics of the SFT view from its present training data.

usage: renormalize_sft_view.py DATA [--dry-run]

Only the training segments count, and each command counts equally. The statistics are
part of a run: a running trainer rejects the new view and a checkpoint cannot be resumed
on it, so do this only between runs. Stop ``publish_sft_view.py`` first; both hold the
same lock. Later publications keep the statistics and warn when the data moves away.
"""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from so101.sft_view import JOINTS, SftView, current, normalization, normalization_warnings, publish, training_joints


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print the statistics, publish nothing')
    args = parser.parse_args()
    store = args.data / 'sft'
    with (store / '.publish.lock').open('a') as lock:
        if not args.dry_run:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = SftView(store / 'revisions' / current(store)).report
        del report['successful_episodes']
        joints = training_joints(report, args.data / 'trajectories')
        old, new = report['normalization'], normalization(joints)
        for kind in ('state', 'action'):
            for name in ('mean', 'std'):
                print(f'{kind}_{name}', dict(zip(JOINTS, zip(np.round(old[f'{kind}_{name}'], 2).tolist(), np.round(new[f'{kind}_{name}'], 2).tolist()))))
        print('warnings before', json.dumps(normalization_warnings(old, joints)))
        report.update(normalization=new, normalization_warnings=normalization_warnings(new, joints))
        print('warnings after', json.dumps(report['normalization_warnings']))
        if not args.dry_run:
            publish(store, report)
            print('revision', current(store))


if __name__ == '__main__':
    main()
