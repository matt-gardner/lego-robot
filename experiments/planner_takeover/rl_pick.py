"""Failed tries of the reinforcement learning run that are to be corrected. usage: rl_pick.py RUN_FOLDER OUT --updates u3 u4 [--most 14]

Writes OUT/only.txt for own_attempts.py (lines "ATTEMPT RANK") and links RUN_FOLDER/attempts into OUT/attempts. Grasps and places only (own_attempts.py takes what comes before the first lift), no pile that is only asked.
Tasks with no success come first, with three of their tries (3, 2 and 1 moments); then two tries of those with 1 to 3 of 8 (3 and 2), one of those with 4 to 6 (3); piles with 40 pieces and more before smaller ones. At most --most tries that are not of the first kind.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from rl_starts import ask_only

parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
parser.add_argument('out', type=Path)
parser.add_argument('--updates', nargs='+', required=True)
parser.add_argument('--most', type=int, default=20)
args = parser.parse_args()
tasks = defaultdict(list)
for line in map(json.loads, (args.run / 'attempts/attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
    if line['attempt'].split('-')[0] in args.updates:
        tasks[line['attempt'].split('-')[0], line['start']].append(line)
first, others = [], []
for (update, name), lines in sorted(tasks.items(), key=lambda item: (item[1][0]['pieces'] < 40, sum(line['success'] for line in item[1]) / len(item[1]))):
    share, bad = sum(line['success'] for line in lines) / len(lines), sorted((line['attempt'] for line in lines if not line['success']), key=lambda attempt: not (args.run / 'attempts/states' / f'{attempt}.states').exists())  # Those with kept states first: another engine build cannot repeat a try from its start.
    pile, late = lines[0]['trajectory'].split('/')[0], lines[0]['late'] or dict(phase='approach', offset_s=0.)
    before_lift = lines[0]['command'] == 'grasp' or lines[0]['command'] == 'place' and (late['phase'] == 'approach' or late['phase'] == 'close' and late['offset_s'] <= 0)  # A place that starts later has its piece in the hand.
    wanted = before_lift and not ask_only(pile)
    number = 0 if not wanted else 3 if share == 0 else 2 if share <= 3 / 8 else 1 if share <= 6 / 8 else 0
    ranks = {3: (3, 2, 1), 2: (3, 2), 1: (3,), 0: ()}[number]  # Moments of each try: at most 6 a task, of which about 4 give a correction; training takes no more.
    (first if share == 0 else others).extend(zip(bad[:number], ranks))
    print(update, name, lines[0]['command'], pile, lines[0]['pieces'], f"{sum(line['success'] for line in lines)}/{len(lines)}", number)
chosen = first + others[:args.most]
(args.out / 'attempts').mkdir(parents=True, exist_ok=True)
for name in ('attempts.jsonl', 'motion', 'decisions', 'states'):
    if not (args.out / 'attempts' / name).is_symlink():
        (args.out / 'attempts' / name).symlink_to((args.run / 'attempts' / name).resolve())
(args.out / 'only.txt').write_text(''.join(f'{name} {rank}\n' for rank in (1, 2, 3) for name, most in chosen if rank <= most))
print(len(chosen), 'tries,', len(first), 'of them of tasks without any success,', sum(most for _, most in chosen), 'moments')
