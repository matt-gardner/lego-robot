"""One command for a round: a folder of a policy's attempts in, the planner's corrections to train on out.

usage: correct_attempts.py DATA ATTEMPTS OUT [--processes 17] [--per-attempt 4] [--failed-only] [--redo EARLIER]

ATTEMPTS is a collection's folder (``attempts.jsonl``, ``motion``, ``decisions``) or a list, as for planner_takeover.py,
which does the work. OUT gets

``decisions/``  what was tried at each decision,
``all/``        every correction that worked, as a whole recording,
``set/``        the chosen ones (so101.correction_selection says how), the folder to hand to the loader,
``report.json`` how many of what, how they are spread, and how long it took.

Run it again after an interruption: finished attempts are not repeated, and the choice is made anew. With
``--per-attempt`` only that many decisions of an attempt are tried, so whether neighbouring ones agree is hardly tested.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from planner_takeover import TRY_S, read_attempts, run
from so101.correction_selection import MOMENTS, choose, describe

REACHES = 0, 140, 180, 210, 235, 270, 400  # Millimetres from the arm's base.
SIDES = 'further out', 'left', 'nearer', 'right'


def middle(values):
    return [round(float(v), 1) for v in np.percentile(values, [25, 50, 75])] if len(values) else None


def spread(rows):
    """How a set is spread, for a report."""
    reach = np.histogram([row['reach'] * 1e3 for row in rows], REACHES)[0]
    return dict(corrections=len(rows), attempts=len({row['name'] for row in rows}), kinds=Counter(row['kind'] for row in rows), stages=Counter(row['stage'] for row in rows),
                reach_mm={f'{a}-{b}': int(n) for a, b, n in zip(REACHES, REACHES[1:], reach)},
                grasp_lies=Counter(SIDES[int((row['side'] + 45) // 90) % 4] for row in rows if row['beside'] > .005),
                beside_mm=middle([row['beside'] * 1e3 for row in rows]), rise_mm=middle([row['rise'] * 1e3 for row in rows]),
                hands_apart_mm=middle([row['apart'] for row in rows if row['apart'] is not None]))


def select(out, names):
    """Choose from ``out/decisions`` and fill ``out/set`` anew. Returns the report."""
    chosen, left, total, saved = [], Counter(), 0, 0
    for name in names:
        path = out / 'decisions' / f'{name}.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as kept:
            rows = describe(result, kept)
        total, saved = total + len(result['decisions']), saved + len(rows)
        some, why = choose(rows)
        chosen += some
        left.update(why)
    fresh = out / '.set.partial'
    shutil.rmtree(fresh, ignore_errors=True)
    for row in chosen:
        source = Path(row['saved'])
        copy = fresh / 'trajectories' / source.parent.name / source.name
        shutil.copytree(source, copy)
        doc = json.loads((copy / 'trajectory.json').read_text())
        doc['correction']['moment'] = row['moment']
        (copy / 'trajectory.json').write_text(json.dumps(doc, indent=1, allow_nan=False) + '\n')
    fresh.mkdir(exist_ok=True)
    shutil.rmtree(out / 'set', ignore_errors=True)
    fresh.rename(out / 'set')
    return dict(decisions=total, could_be_saved=saved, left_out=dict(left), chosen=spread(chosen), moments={name: spread([row for row in chosen if row['moment'] == name]) for name in MOMENTS},
                rows=[{key: row[key] for key in ('name', 'decision', 'kind', 'moment', 'saved')} for row in chosen])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=17)
    parser.add_argument('--per-attempt', type=int, help='try only this many decisions of each attempt')
    parser.add_argument('--failed-only', action='store_true', help='leave out attempts that succeeded')
    parser.add_argument('--redo', type=Path, help='an earlier decisions folder to take over what worked without backing up')
    parser.add_argument('--tries', type=int, default=4)
    parser.add_argument('--most', type=float, default=8, help='ways to try at one decision; what works after many failures is not chosen anyway')
    parser.add_argument('--early', action='store_true', help='hands that still move get going at once too (grasp_continuation.Early)')
    args = parser.parse_args()
    began, out, attempts = time.time(), args.out, [row for row in read_attempts(args.attempts) if not (args.failed_only and row.get('success'))]
    args.out, args.corrections, args.first_decision, args.before_contact, args.try_seconds = out / 'decisions', out / 'all', 0, False, TRY_S
    args.out.mkdir(parents=True, exist_ok=True)
    waiting = sum(not (args.out / f"{row['name']}.json").exists() for row in attempts)
    run(args, attempts)
    names = [row['name'] for row in attempts]
    report = dict(select(out, names), attempts=len(names), without_result=[name for name in names if not (args.out / f'{name}.json').exists()],
                  this_run=dict(attempts=waiting, minutes=round((time.time() - began) / 60, 1), processes=args.processes))
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({key: value for key, value in report.items() if key != 'rows'}, indent=1))
    return bool(report['without_result'])


if __name__ == '__main__':
    sys.exit(main())
