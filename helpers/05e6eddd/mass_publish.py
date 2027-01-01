"""mass_publish.py [--do] SET   Hands the answers of a closed set other-commands/SET to the continuous loop (loop/FORMAT.txt): folder by rename, then a line in answered-held.jsonl with source "mass".
At most 4 answers a task (pile and piece) over both lists, none on a pile that is never taught. Skips what is published already, so it may be run again. Without --do it only counts."""
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import barred_piles

MOST = 4
do, name = '--do' in sys.argv, sys.argv[-1]
B, A = Path('/mnt/data/lego-planner-takeover'), Path('/tmp/audit')
L, O = B / 'loop', B / 'other-commands'
names = lambda path: set(re.findall(r'pile_\d+', path.read_text()))
barred = json.loads((O / 'dagger-7/barred-piles.json').read_text())['barred']
never = barred_piles.never()


def lines(path):
    return [json.loads(text) for text in path.read_text().splitlines() if text.strip()] if path.exists() else []


def frames_of(saved):
    """What frames_of.py measured for the grasps of the folder that ``saved`` lies in."""
    path = saved.parents[2] / 'frames.json'
    return json.loads(path.read_text()) if path.exists() else {}


answers, published = Counter(), set()
for path in (L / 'answered.jsonl', L / 'answered-held.jsonl'):
    for row in lines(path):
        published.add(row['trajectory'])
        if row.get('source') == 'test':
            continue
        target = row.get('target')
        if target is None:
            target = json.loads((L / 'answered/trajectories' / row['trajectory'] / 'trajectory.json').read_text())['command']['target_index']
        answers[row['trajectory'].split('/')[0], int(target)] += 1

assert (O / name / 'CLOSED').exists()
played = {row.get('start') for row in map(json.loads, (L / 'plays/attempts.jsonl').read_text().splitlines())}  # These may be taught (a2941810): by the task's name, as a piece may be in several.
tasks = {(row['trajectory'].split('/')[0], int(row['target'])) for path in (L / 'tasks').glob('*.json') for row in json.loads(path.read_text()) if row['name'] not in played}  # Never teach what the loop has yet to play.
kinds, count, keys = json.loads((O / name / 'kinds.json').read_text()), Counter(), (O / name / 'use.txt').read_text().split()
for i in np.random.default_rng(1).permutation(len(keys)):  # Which answers of a full task are kept is chance.
    key = keys[i]
    pile, saved = key.split('/')[0], (O / name / 'trajectories' / key).resolve()
    doc = json.loads((saved / 'trajectory.json').read_text())
    task = pile, int(doc['command']['target_index'])
    if key in published:
        count['published before'] += 1
    elif pile in never or not int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5:
        count['left out: a pile that is never taught'] += 1
    elif task in tasks:
        count['left out: a task of the loop'] += 1
    elif answers[task] >= MOST:
        count[f'left out: its task has {MOST} answers already'] += 1
    elif doc['command']['phrase'] == 'grasp' and saved.name not in frames_of(saved):
        count['left out: a grasp without its frames (frames_of.py)'] += 1
    else:
        frames = dict(frames=frames_of(saved)[saved.name]) if doc['command']['phrase'] == 'grasp' else {}
        if do:
            there = L / 'answered/trajectories' / key
            partial = there.with_name(f'.{there.name}.part')
            there.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(saved, partial)
            os.rename(partial, there)
            with open(L / 'answered-held.jsonl', 'a') as file:
                file.write(json.dumps(dict(trajectory=key, command=doc['command']['phrase'], kind=dict([('far out: from rest', 'far place')]).get(kinds[doc['recording_id']], kinds[doc['recording_id']]), source='mass', from_attempt=None, made_at=round(time.time()), target=task[1], set=name, **frames)) + '\n')
        answers[task] += 1
        count['published' if do else 'to publish'] += 1
print(name, len(keys), dict(count))
