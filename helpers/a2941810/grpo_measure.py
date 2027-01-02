"""The 40 fixed tasks of the RL test, before against after: the same tasks, seeds and engine. usage: rl_measure.py FOLDER [FOLDER ...]     below other-commands, the first is the one before"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def read(folder):
    rows = [json.loads(line) for line in (P / folder / 'attempts/attempts.jsonl').read_text().splitlines()]
    return {(r['start'], r['number']): r for r in rows if r.get('success') is not None}


first = read(sys.argv[1])
from play_groups import group_of
kind = lambda r: ('1 from rest, ' + {'place': 'ordinary place', 'grasp': 'ordinary grasp', 'piece': 'piece far', 'far': 'goal far', 'push': 'push', 'view': 'view'}[group_of(r)]) if r['test_kind'] == 'whole' else f"2 kept state, {r['command']}"
print(sys.argv[1], sum(bool(r['success']) for r in first.values()), 'of', len(first))
for name in sys.argv[2:]:
    now = read(name)
    both = sorted(first.keys() & now.keys())
    before, after = (np.array([bool(own[k]['success']) for k in both]) for own in (first, now))
    tasks = sorted({k[0] for k in both})
    gain = {t: sum(int(a) - int(b) for k, a, b in zip(both, after, before) if k[0] == t) for t in tasks}
    rng = np.random.default_rng(0)
    spread = np.percentile([sum(gain[t] for t in rng.choice(tasks, len(tasks))) for _ in range(4000)], (2.5, 97.5))
    print(f"{name}: {after.sum()} against {before.sum()} of {len(both)} on both sides | gained {(after & ~before).sum()} lost {(before & ~after).sum()} | change {after.sum() - before.sum():+d}, 95% range over tasks {spread[0]:+.0f} to {spread[1]:+.0f} | a gain counts from +13 (fixed beforehand)")
    of, won, was = Counter(), Counter(), Counter()
    for k, a, b in zip(both, after, before):
        of[kind(first[k])] += 1; won[kind(first[k])] += int(a); was[kind(first[k])] += int(b)
    print('   ', {k: f'{was[k]} -> {won[k]} of {n}' for k, n in sorted(of.items())})
if any(name.startswith(('grpo2-measure-', 'grpo2-more-', 'grpo-more-start')) for name in sys.argv[2:]):  # The dashboard's file. Here, since grpo2.sh runs for days and calls this after every measurement.
    try:
        import grpo2_evaluations
        grpo2_evaluations.main()
    except Exception as problem:  # Never a reason to stop the run.
        print('evaluations.jsonl not written:', repr(problem))
