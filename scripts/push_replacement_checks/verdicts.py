"""Verdict on every successful replacement: usable, or why not. Kept in a file, so each recording is read once.

A replacement counts only if it loads, passes the publisher's check and never lifts on open table: at each lift another
piece lies within 30 mm of the target, and there was no free way round along the table.
"""
import json, sys
from pathlib import Path
sys.path[:0] = ['/workspace/lego-data/src', '/workspace/lego-data/scripts', '/tmp/feas']
import collect_trajectories, replace_pushes  # Before open_lifts, which puts an older checkout first on the path.
from so101 import arm_planner, outcome_check
from so101.trajectory_data import load_trajectory
import open_lifts
assert arm_planner.__file__.startswith('/workspace/lego-data/') and collect_trajectories.__file__.startswith('/workspace/lego-data/')
D = Path('/mnt/dockyard/lego-robot-data/data')
LOG = D / 'collection-logs/push-replacements.jsonl'
VERDICTS = D / 'collection-logs/push-replacements-verdicts.jsonl'


def judge(folder):
    """``dict(id, reason, strokes, lifts)``; an empty reason means the recording counts."""
    folder = Path(folder)
    name = '/'.join(folder.parts[-2:])
    try:
        why, found = outcome_check.problem(load_trajectory(folder).validate()), open_lifts.one(folder)
    except Exception as error:
        return dict(id=name, reason='unreadable: ' + repr(error)[:150], strokes=0, lifts=[])
    if why or found is None:
        return dict(id=name, reason=str(why or 'not usable for training'), strokes=0, lifts=[])
    far = [f"{l['near_mm']} mm" for l in found['lifts'] if l['near_mm'] > 30]
    free = sum(l['way_free'] for l in found['lifts'] if l['near_mm'] <= 30)
    reasons = [f"{len(far)} lift(s) with the nearest other piece {', '.join(far)} away"] * bool(far) + [f'{free} lift(s) although the way round was free'] * bool(free)
    return dict(id=name, reason='; '.join(reasons), strokes=found['strokes'], lifts=found['lifts'])


def rows():
    return [json.loads(line) for line in LOG.read_text().splitlines()]


def keep(verdict):
    with VERDICTS.open('a') as out:
        out.write(json.dumps(verdict) + '\n')


def verdicts(log):
    """The verdict on every success in ``log``; new ones are judged here."""
    known = {v['id']: v for v in map(json.loads, VERDICTS.read_text().splitlines())} if VERDICTS.exists() else {}
    for row in log:
        name = '/'.join(row['folder'].split('/')[-2:]) if row.get('success') else None
        if name and name not in known:
            known[name] = judge(row['folder'])
            keep(known[name])
    return known
