"""Reserve piles for new validation recordings, show progress, and close the set before a run.

usage: validation_piles.py DATA status
       validation_piles.py DATA reserve [--count 50] [--fewest-pieces 1] [--most-pieces 69] [--seed 0] [--next]
       validation_piles.py DATA close
       validation_piles.py DATA hold --set NAME [--count 50] [--fewest-pieces 1] [--most-pieces 69] [--seed 0]
       validation_piles.py DATA hold --set NAME --from FOLDER [--piles PILE ...]
       validation_piles.py DATA next --set NAME

``reserve`` picks at random among piles of that size that have no recording and no
logged attempt, and publishes a view that holds them out. Restart running collectors
afterwards: they read reserved piles only when they start. Then record with
``collect_trajectories.py --validation`` and let ``publish_sft_view.py`` add the results.
A running trainer refuses a view with other reserved piles, so during a run use ``--next``:
it only notes the piles beside the view, in ``sft/next_validation_piles.json``. Collectors and
publisher hold them out from then on; ``correct_sft_view.py --validation open`` takes them in.
``close`` fixes the validation set. A trainer needs that, because it accepts a later view
only when the validation set is unchanged. Stop ``publish_sft_view.py`` before changing
anything here; both hold the same lock.

Every training generation gets a fresh validation set. ``hold`` keeps untouched piles for a later one, under a name in
``sft/held_piles.json``, and may be repeated to add to a set. Nothing recorded on them can enter training. Record on them
with ``collect_trajectories.py --validation --set NAME``. ``next`` hands one whole set over to the next opening, as if
picked with ``reserve --next``. Both are allowed during a run.
"""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import random

from so101.cloud_checkpoint import atomic_json
from so101.pile_catalog import digest
from so101.sft_view import SftView, current, held_sets, next_validation_piles, publish, reserve_validation, upcoming_piles


def touched(data):
    """Piles with a recording folder or a logged attempt."""
    names = {folder.name for folder in (data / 'trajectories').glob('pile_*')}
    for log in (data / 'collection-logs').glob('*.jsonl'):
        names |= {row['pile'] for line in log.read_text().splitlines() if line and 'pile' in (row := json.loads(line))}  # Other logs name no pile.
    return names


def choose(data, report, count, most, seed, fewest=1):
    taken = {row['pile_sha256'] for row in (*report['recordings'].values(), *report['reserved_entries'])} | set(upcoming_piles(data / 'sft').values()) | set(report.get('retired_validation_piles', {}).values())
    used, free = touched(data), {}
    for path in sorted((data / 'piles').glob('pile_*/pile.json')):
        body = path.read_bytes()
        if path.parent.name not in used and digest(body) not in taken and fewest <= len(json.loads(body)['plan']) <= most:
            free[path.parent.name] = digest(body)
    if len(free) < count:
        raise SystemExit(f'only {len(free)} untouched piles have {fewest} to {most} pieces')
    return {name: free[name] for name in sorted(random.Random(seed).sample(sorted(free), count))}


def status(report):
    piles, held = report.get('validation_piles', {}), {key.rsplit('/', 1)[0] for key in report['validation_segments']}
    groups = {'original': Counter(), 'new': Counter()}
    for row in report['recordings'].values():
        if row['trajectory'] in held:
            groups['new' if row['pile_sha256'] in piles.values() else 'original'][row['command']] += 1
    return dict(closed=bool(report.get('validation_closed')), recordings={name: dict(count) for name, count in groups.items()}, reserved_piles=sorted(piles))


def arriving(data, report, folder, wanted=None):
    """Finished piles in ``folder`` that are not in the data yet, so that they can be held before any collector sees them."""
    found = {path.parent.name: digest(path.read_bytes()) for path in sorted(folder.glob('pile_*/pile.json')) if not wanted or path.parent.name in wanted}
    if missing := set(wanted or ()) - set(found):
        raise SystemExit(f'not in {folder}: {sorted(missing)}')
    if not found:
        raise SystemExit(f'no piles in {folder}')
    present = {path.parent.name: digest(path.read_bytes()) for path in (data / 'piles').glob('pile_*/pile.json')}
    names = set(present) | set(upcoming_piles(data / 'sft')) | touched(data)
    hashes = {*present.values(), *upcoming_piles(data / 'sft').values(), *(row['pile_sha256'] for row in (*report['recordings'].values(), *report['reserved_entries']))}
    if known := sorted(name for name, sha in found.items() if name in names or sha in hashes):
        raise SystemExit(f'already in the data or held: {known}')
    if len(set(found.values())) < len(found):
        raise SystemExit('two of these piles are the same')
    return found


def change_held_sets(args, store):
    """Add piles to a named future set, or hand one over to the next opening. Piles are never in both files for long, nor in neither."""
    with (store / '.held.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sets = held_sets(store)
        if args.action == 'hold':
            report = SftView(store / 'revisions' / current(store)).report
            piles = (arriving(args.data, report, args.source, args.piles) if args.source
                     else choose(args.data, report, args.count, args.most_pieces, args.seed, args.fewest_pieces))
            atomic_json(store / 'held_piles.json', {**sets, args.set: {**sets.get(args.set, {}), **piles}})
        else:
            if args.set not in sets:
                raise SystemExit(f'no held set {args.set!r}; there are {sorted(sets)}')
            piles = sets.pop(args.set)
            atomic_json(store / 'next_validation_piles.json', {**next_validation_piles(store), **piles})
            atomic_json(store / 'held_piles.json', sets)
        print(json.dumps({args.set: piles}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('action', choices=('status', 'reserve', 'close', 'hold', 'next'))
    parser.add_argument('--set', help='name of a future validation set, for hold and next')
    parser.add_argument('--from', dest='source', type=Path, help='with hold: take the new piles in this folder, before they are moved into the data')
    parser.add_argument('--piles', nargs='+', help='with --from: only these')
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--fewest-pieces', type=int, default=1)
    parser.add_argument('--most-pieces', type=int, default=69)
    parser.add_argument('--next', action='store_true', help='only note the piles for the next time the set is opened; allowed during a run')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    store = args.data / 'sft'
    if (args.action in ('hold', 'next')) != bool(args.set):
        parser.error('hold and next need --set NAME, and only they take it')
    if (args.source or args.piles) and (args.action != 'hold' or not args.source):
        parser.error('--from belongs to hold, and --piles to --from')
    if args.set:
        return change_held_sets(args, store)
    with (store / '.publish.lock').open('a') as lock:
        if args.action != 'status' and not args.next:  # The note is no part of a view, and a run's publisher keeps the lock.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = SftView(store / 'revisions' / current(store)).report
        if args.action != 'status':
            del report['successful_episodes']
            if args.action == 'reserve':
                piles = choose(args.data, report, args.count, args.most_pieces, args.seed, args.fewest_pieces)
                if args.next:
                    atomic_json(store / 'next_validation_piles.json', {**next_validation_piles(store), **piles})
                    print(json.dumps(dict(next_validation_piles=piles), indent=1))
                    return
                reserve_validation(report, piles)
            else:
                report['validation_closed'] = True
            publish(store, report)
        print(json.dumps(dict(revision=current(store), **status(report), held_sets={name: len(piles) for name, piles in held_sets(store).items()}), indent=1))


if __name__ == '__main__':
    main()
