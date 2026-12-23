"""Repeat logged attempts in the current engine build and compare their success with the log.

usage: repeat_attempts.py DATA LOG OUT --engine PREFIX [--command grasp] [--since TIME] [--fewest-pieces N] [--limit N]

Each attempt is planned again from its logged seed. It counts only if that finds the same piece at the same
place, because then both builds ran the same scene. Nothing is added to the dataset. OUT gets one line per
attempt, and a second run with the same OUT continues where the first stopped.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

import collect_trajectories as collector
from so101.demo_recorder import ENGINE_SHA256

SAME = 'target', 'target_azimuth_rad', 'target_radius_m', 'pile_turn_rad'


class Finished(Exception):
    """Carries a repeated attempt's result out before it could be saved."""


def logged(log, prefix, command, since='', fewest=1):
    """Finished attempts of ``command`` recorded with the engine build whose checksum starts with ``prefix``.

    Rows without a checksum come from the first build, for which ``prefix`` is ``none``.
    """
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    return [row for row in rows if row.get('command') == command and row.get('success') is not None and row.get('pieces', 0) >= fewest
            and row.get('engine_sha256', 'none').startswith(prefix) and row.get('finished', '') >= since]


def repeat(data, row, record):
    """The new success and outcome of a logged attempt, or None if planning no longer gives the same scene."""
    def run(arm, pile, scene, command, target, plan, placement, timing=None):
        now = dict(placement, target=target)
        if any(not np.isclose(now[name], row[name], rtol=0, atol=1e-9) for name in SAME):
            raise Finished(None)
        doc, _, report = record(arm, pile, scene, command, target, plan, placement, timing)
        raise Finished((bool(doc['success']), report))

    previous, collector.record = collector.record, run
    try:
        collector.attempt(data, None, row['pile'], row['command'], row['cell'], set(), row['seed'])
    except Finished as finished:
        return finished.args[0]
    finally:
        collector.record = previous
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('log', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--engine', required=True, help='start of the checksum of the build to compare with, or none')
    parser.add_argument('--command', choices=collector.COMMANDS, default='grasp')
    parser.add_argument('--since', default='', help='only attempts finished after this UTC time')
    parser.add_argument('--fewest-pieces', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    results = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {row['seed'] for row in results}
    rows = logged(args.log, args.engine, args.command, args.since, args.fewest_pieces)
    for row in np.random.default_rng(0).permutation(np.array(rows, object))[:args.limit]:
        if row['seed'] in done:
            continue
        started, result = time.time(), repeat(args.data, row, collector.record)
        results.append(dict(seed=row['seed'], pile=row['pile'], pieces=row['pieces'], before=bool(row['success']), before_outcome=row.get('outcome'), before_seconds=row['seconds'],
                            same_scene=result is not None, engine_sha256=ENGINE_SHA256, after=result and result[0], after_outcome=result and result[1], seconds=time.time() - started))
        with args.out.open('a') as file:
            file.write(json.dumps(results[-1], default=float) + '\n')
    pairs = Counter((row['before'], row['after']) for row in results if row['same_scene'])
    print(f"same scene {sum(pairs.values())} of {len(results)}; both succeed {pairs[True, True]}, both fail {pairs[False, False]}, "
          f"only the logged build succeeds {pairs[True, False]}, only this build succeeds {pairs[False, True]}")


if __name__ == '__main__':
    sys.exit(main())
