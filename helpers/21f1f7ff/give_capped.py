"""Hands over good answers to RL plays that were left out only because the task had its usual number already. usage: give_capped.py ATTEMPT ...; environment as in give-flush.sh, and no worker may be running"""
import json
from pathlib import Path
import sys
import types

import loop_worker as W

W.begin()
desk = W.Desk(types.SimpleNamespace(loop=W.DATA / 'loop', work=W.DATA / 'work/loop-worker', now_seed=201))
desk.held()
there = {row['attempt']: row for row in W.lines(W.DATA / 'loop/plays/attempts.jsonl') if row['attempt'] in sys.argv[1:]}
for row in W.lines(W.DATA / 'work/loop-worker/left-out.jsonl'):
    if row['from_attempt'] in there and row['why'] == 'enough for this task' and Path(row['folder']).is_dir():
        W.restored()
        print(row['trajectory'], row['kind'], desk.give(dict(saved=row['folder'], audit=W.audited(Path(row['folder'])), moment=row['kind']), 'play', row['from_attempt'], W.seconds_of(there[row['from_attempt']]['played_at'])))
print(dict(desk.counts))
