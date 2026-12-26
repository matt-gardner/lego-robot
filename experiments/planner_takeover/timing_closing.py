"""How long does the hand wait in place before the jaws are told to shut, and does success depend on it? usage: timing_closing.py DATA AUDIT_DIR OUT.json [--processes 5]

The same ruler for policy attempts, ordinary recordings (200 random) and corrections of the near mirror and closing sets (200 random each), looked at every 0.1 s.
in place   within 4 mm level, 4 mm of the height and 10 degrees of a fitting grasp, jaws not told to shut
wait       from the first such look to the first order to shut
Fixed before looking: quick up to 0.5 s, middle, slow over 1.0 s. Success "depends on the wait" if quick against slow differs with a 95% range over piles that leaves out 0, also among those still in place when they shut.
Attempts that shut without having been in place, or never shut, are counted apart. This compares what happened, not what would happen if the same hand had waited longer or shorter.
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path
import traceback

import place_error
import numpy as np

from from_rest import Judge
from planner_takeover import read_attempts
from so101 import grasp_continuation as continuation
from so101.trajectory_data import load_trajectory

HOME = Path('/mnt/data/lego-planner-takeover')
EVERY = 3
ready = lambda at: bool(at and at['level'] < 4 and abs(at['high']) < 4 and abs(at['turn']) < 10)


def follow(judge, time, joints, poses, told_shut, first):
    """Looks from ``first`` until the jaws are told to shut."""
    end = next((k for k in range(first, len(time)) if told_shut[k]), None)
    looks = []
    for k in range(first, len(time) if end is None else end, EVERY):
        looks.append((float(time[k] - time[first]), judge(poses[k], joints[k])))
    at = None if end is None else judge(poses[end], joints[end])
    when = [s for s, look in looks if ready(look)]
    shut = None if end is None else float(time[end] - time[first])
    if ready(at) and not when:
        when = [shut]
    keep = lambda look: look and {key: look[key] for key in ('level', 'high', 'turn')}
    return dict(first_ready=when[0] if when else None, looks_ready=len(when), shut=shut, at=keep(at), ready_at_shut=ready(at), starts_ready=bool(when and when[0] == 0))


def study(job):
    if 'motion' in job:
        recording = load_trajectory(place_error.DATA / 'trajectories' / job['recording'])
        with np.load(job['motion'], allow_pickle=False) as file, np.load(job['plans'], allow_pickle=False) as plans:
            time, joints, poses, orders, start = file['time_s'], file['joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'].astype(float), file['requested_joint_targets_rad'], plans['time_s'][0]
        first = int(np.argmin(np.abs(time - start)))
        ticks = np.clip((time / .002).round().astype(int) - 1, 0, len(orders) - 1)
        row = dict(group=job['group'], name=job['name'], pile=job['recording'].split('/')[0], success=bool(job['success']), kind=job['start_kind'])
    else:
        recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
        entry, orders = recording.doc.get('correction'), recording['requested_joint_targets_rad']
        begin = entry['decision_tick'] if entry else int(np.flatnonzero(recording['tick_phase'] == 'approach')[0])
        joints, poses, ticks = recording['joint_positions_rad'].astype(float), recording['body_poses_xyz_wxyz'].astype(float), np.clip(recording.observation_ticks, 0, len(orders) - 1)
        first, time = int(np.searchsorted(ticks, begin, side='left')), recording.observation_ticks * .002
        row = dict(group=job['group'], name=Path(job['folder']).name, pile=recording.doc['pile_id'], success=True, kind=(entry or {}).get('kind'))
    return dict(row, **follow(Judge(recording, recording.command['target_index']), time, joints, poses, orders[ticks, 5] < continuation.SHUT, first))


def one(job):
    try:
        return study(job)
    except Exception:
        return dict(group=job['group'], error=traceback.format_exc()[-300:])


def over_piles(a, b):
    """Success of ``a`` minus ``b``, range over piles drawn anew."""
    piles = sorted({row['pile'] for row in a + b})
    sums = np.array([[sum(r['success'] for r in some if r['pile'] == p) for p in piles] + [sum(r['pile'] == p for r in some) for p in piles] for some in (a, b)], float).reshape(2, 2, -1)
    drawn = np.random.default_rng(1).integers(len(piles), size=(4000, len(piles)))
    totals = sums[:, :, drawn].sum(-1)
    with np.errstate(all='ignore'):
        gap = totals[0, 0] / totals[0, 1] - totals[1, 0] / totals[1, 1]
    low, high = np.nanpercentile(gap, [2.5, 97.5])
    return f'{np.mean([r["success"] for r in a]) - np.mean([r["success"] for r in b]):+.0%} [{low:+.0%}, {high:+.0%}]'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=5)
    args = parser.parse_args()
    if not args.out.exists():
        jobs, rng = [], np.random.default_rng(4)
        for number in range(6, 14):
            jobs += [dict(row, group='670, training piles') for row in read_attempts(HOME / f'attempts-{number}') if row['weights']['sha256'].startswith('36dd29a9')]
        for name, folder in (('670, the 106', 'r2-step670'), ('B, the 106', 'test-b-averaged'), ('G, the 106', 'depth-mask-image-averaged')):
            jobs += [dict(row, group=name) for row in read_attempts(HOME / f'EVALUATION-ONLY-old-test-grasps-{folder}')]
        ordinary = json.loads((args.folder / 'ordinary.json').read_text())
        jobs += [dict(group='ordinary recordings', folder=ordinary[k]['folder']) for k in rng.permutation(len(ordinary))[:200]]
        fixes = json.loads((args.folder / 'corrections-final.json').read_text())
        for name in ('grasp-mirror-near-20261226', 'grasp-closing-20261226'):
            some = [job['folder'] for job in fixes if job['set'] == name]
            jobs += [dict(group=name, folder=some[k]) for k in rng.permutation(len(some))[:200]]
        print(len(jobs), 'jobs', flush=True)
        with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
            args.out.write_text(json.dumps(list(pool.imap_unordered(one, jobs, chunksize=4))))
    rows = json.loads(args.out.read_text())
    print(len(rows), 'rows,', sum('error' in row for row in rows), 'errors', next((row['error'] for row in rows if 'error' in row), ''))
    groups = defaultdict(list)
    for row in rows:
        if 'error' not in row:
            groups[row['group']].append(row)
            if row['group'].startswith('670'):
                groups['670, all'].append(row)
    for name, some in sorted(groups.items()):
        kinds = Counter('never in place' if row['first_ready'] is None else 'in place, never shuts' if row['shut'] is None else 'in place, shuts' for row in some)
        waited = [dict(row, wait=row['shut'] - row['first_ready']) for row in some if row['first_ready'] is not None and row['shut'] is not None]
        print(f'\n== {name}: {len(some)};', dict(kinds), '; success where never in place', f"{np.mean([row['success'] for row in some if row['first_ready'] is None] or [0]):.0%}", ', in place but never shut', f"{np.mean([row['success'] for row in some if row['first_ready'] is not None and row['shut'] is None] or [0]):.0%}")
        if not waited:
            continue
        for words, chosen in (('all', waited), ('not in place from the first moment', [row for row in waited if not row['starts_ready']])):
            if chosen:
                print(f"   wait, {words} ({len(chosen)}): 10/25/50/75/90% {np.percentile([row['wait'] for row in chosen], [10, 25, 50, 75, 90]).round(1).tolist()} s; still in place when it shuts {np.mean([row['ready_at_shut'] for row in chosen]):.0%}")
        if name[:3] in ('670', 'B, ', 'G, '):
            for words, chosen in (('all', waited), ('still in place when it shuts', [row for row in waited if row['ready_at_shut']])):
                parts = {'quick': [r for r in chosen if r['wait'] <= .5], 'middle': [r for r in chosen if .5 < r['wait'] <= 1.], 'slow': [r for r in chosen if r['wait'] > 1.]}
                print(f'   success, {words}:', ', '.join(f"{key} {sum(r['success'] for r in part)} of {len(part)}" + (f" ({np.mean([r['success'] for r in part]):.0%})" if part else '') for key, part in parts.items()),
                      '; quick minus slow', over_piles(parts['quick'], parts['slow']) if min(len(parts['quick']), len(parts['slow'])) > 4 else '-')


if __name__ == '__main__':
    main()
