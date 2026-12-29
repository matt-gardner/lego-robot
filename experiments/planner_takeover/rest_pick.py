"""Failed tries that began at rest, for own_attempts.py with FROM_REST=1. usage: rest_pick.py ATTEMPTS_FOLDER OUT [--updates u6 u7 ...] [--task 4]

ATTEMPTS_FOLDER is a round's own (whole attempts) or the reinforcement learning run's (starts named TASK_rest). Writes OUT/only.txt ("ATTEMPT RANK") and links the folder as OUT/attempts, with CLOSED.
Of each pile and piece at most --task moments: one a try, and the second of a try only where there are fewer tries. Grasps and places; no pile that is only asked. Those with kept states first.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from rl_starts import ask_only

parser = argparse.ArgumentParser()
parser.add_argument('attempts', type=Path)
parser.add_argument('out', type=Path)
parser.add_argument('--updates', nargs='*')
parser.add_argument('--task', type=int, default=4)
args = parser.parse_args()
tasks = defaultdict(list)
for line in map(json.loads, (args.attempts / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
    if line['success'] or line['command'] not in ('grasp', 'place') or args.updates and line['attempt'].split('-')[0] not in args.updates:
        continue
    pile, rest = line['trajectory'].split('/')[0], line['start'].endswith('_rest') if args.updates else line['kind'] == 'whole'
    if rest and not ask_only(pile):
        tasks[pile, line['target']].append(line['attempt'])
rows = []
for attempts in tasks.values():
    attempts.sort(key=lambda attempt: not (args.attempts / 'states' / f'{attempt}.states').exists())
    rows += [(rank, attempt) for rank in (1, 2) for attempt in attempts][:args.task]
rows.sort(key=lambda row: row[0])
(args.out / 'attempts').mkdir(parents=True, exist_ok=True)
for name in ('attempts.jsonl', 'motion', 'decisions', 'states'):
    if not (args.out / 'attempts' / name).is_symlink() and (args.attempts / name).exists():
        (args.out / 'attempts' / name).symlink_to((args.attempts / name).resolve())
(args.out / 'attempts/CLOSED').touch()
(args.out / 'only.txt').write_text(''.join(f'{attempt} {rank}\n' for rank, attempt in rows))
print(len(tasks), 'tasks,', len({attempt for _, attempt in rows}), 'tries,', len(rows), 'moments', Counter(rank for rank, _ in rows))
