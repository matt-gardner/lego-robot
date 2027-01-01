"""Hands the lessons of work/flush over, each audited first: wrong/ (jaws shut on the like piece or on both), rest/ (whole grasps). usage: give_flush.py [--try]"""
from collections import Counter
import json
from pathlib import Path
import sys
import types

import loop_worker as W

W.begin()
data, banned = W.DATA / 'data', set(Path('/tmp/planner/banned-any-size.txt').read_text().split())
for part, seed in (('wrong', 703), ('rest', 704)):
    desk = W.Desk(types.SimpleNamespace(loop=W.DATA / 'loop', work=W.DATA / 'work/loop-worker', now_seed=seed))
    desk.held()
    named, given = Counter(), 0
    for path in sorted((W.DATA / 'work/flush' / part / 'all/trajectories').glob('pile_*/traj_*')):
        if path.parent.name in banned or W.ask_only(path.parent.name):
            named['pile not to be taught'] += 1
            continue
        W.restored()
        audit = (W.audited_out if part == 'wrong' else W.audited)(path)
        named[', '.join(audit['named']) or 'nothing'] += 1
        if '--try' not in sys.argv:
            made = json.loads((path / 'trajectory.json').read_text())['correction']['made']
            given += desk.give(dict(saved=str(path), audit=audit, moment='a like piece beside it: ' + made.removeprefix('wrong piece: ').removeprefix('elsewhere, ')), 'mass', None, None)
    print(part, 'audit', dict(named), 'handed over', given, {key: n for key, n in desk.counts.items()})
