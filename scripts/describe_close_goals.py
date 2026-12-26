"""Which sides of its goal each held piece of a --close-goals set has an answer for, and which not.

usage: describe_close_goals.py OUT

Every recording says in ``correction.from_goal_mm`` where the piece is from its goal at the decision (out, up, side, and
``goal``: below, too_near, too_far, too_left or too_right). This writes OUT/close-goals.json: the same for all ``recordings``, and
for each of the ``states`` what was answered, what failed and why, and what is missing. A goal across a wall is not asked for.
"""
from collections import Counter
import json
from pathlib import Path
import sys

GOALS = 'below', 'too_near', 'too_far', 'too_left', 'too_right'


def describe(root):
    recordings, states = {}, {}
    for path in sorted((root / 'states').glob('*.json')):
        for state in json.loads(path.read_text())['states']:
            entry = states[state['id']] = dict(answered=[], failed={}, still_s=state.get('still_s'), held=bool(state['pressed'] or state['lifted']))
            for row in state['rows']:
                where = row['from_goal_mm']
                if row.get('saved') and Path(row['saved']).exists():
                    recordings[Path(row['saved']).name] = dict(where, kind=row['kind'], state=state['id'])
                    entry['answered'].append(where['goal'])
                else:
                    entry['failed'][where['goal']] = str(row.get('left_out') or row['why'])
            entry['missing'] = [goal for goal in GOALS if goal not in entry['answered']]
    return dict(recordings=recordings, states=states)


def main():
    root = Path(sys.argv[1])
    found = describe(root)
    (root / 'close-goals.json').write_text(json.dumps(found, indent=1) + '\n')
    held = [row for row in found['states'].values() if row['held']]
    print(len(held), 'states with a held piece,', len(found['states']) - len(held), 'without;', len(found['recordings']), 'recordings; the piece is', dict(Counter(row['goal'] for row in found['recordings'].values())))
    print('complete states', sum(not row['missing'] for row in held), '; missing', dict(Counter(goal for row in held for goal in row['missing'])), '; not asked', dict(Counter(goal for row in held for goal in row['missing'] if goal not in row['failed'])))
    print('failed', Counter((goal, why[:40]) for row in held for goal, why in row['failed'].items()).most_common(8))


if __name__ == '__main__':
    sys.exit(main())
