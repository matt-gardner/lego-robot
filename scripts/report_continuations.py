"""What continue_commands.py has made: success by command, stage and way, piles, reaches, and why the rest failed.

usage: report_continuations.py OUT [--lists]

A state that cannot be asked for (the arm touches a piece already and should view, the piece is at its goal already) is
counted apart as "nothing to do". ``--lists`` writes OUT/lists/COMMAND.txt with the folders of the saved recordings.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from continue_commands import ANSWER_S

NOTHING = ('touches a piece already', 'in the middle already', 'at its goal already')


def out_of_time(row):
    """Whether a limit on time ended any way tried for this command, or all of them. It might have worked with more."""
    return row['seconds'] > ANSWER_S[row['command']] or any('simulation too slow' in str(report.get('why')) for report in row['tries'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--lists', action='store_true')
    args = parser.parse_args()
    results = [json.loads(path.read_text()) for path in sorted((args.out / 'states').glob('*.json'))]
    states = [state for result in results for state in result['states']]
    died = sum('died' in result for result in results)
    errors = Counter(result['error'][:90] for result in results if 'error' in result and 'died' not in result)
    named = {Path(row['saved']).resolve() for state in states for row in state['rows'] if row.get('saved')}
    unnamed = sum(path.resolve() not in named for path in (args.out / 'trajectories').glob('*/*'))
    print(f'process died: {died} starts without a result; recordings no result names (being made, or left by a killed process): {unnamed}')
    rows = [dict(row, pile=state['recording'].split('/')[0], state=state['id'], shift=state['shift_mm']) for state in states for row in state['rows']]
    print(f"{len(states)} states on {len({state['recording'].split('/')[0] for state in states})} piles; {len(rows)} commands asked; {sum(row['success'] for row in rows)} worked, {sum(bool(row.get('saved')) for row in rows)} of them saved; "
          f"left out {dict(Counter(row['left_out'] for row in rows if row.get('left_out')))}; from a stuck hand {sum(bool(row.get('stuck')) for row in rows)}; "
          f"{len(errors) and sum(errors.values())} errors {dict(errors)}")
    for row in rows:  # Files taken out of the set later on stay in the results.
        row['taken_out'] = bool(row.get('saved')) and not Path(row['saved']).exists()
        row['saved'] = None if row['taken_out'] else row.get('saved')
    kept = [row for row in rows if row['saved']]
    groups = defaultdict(list)
    for row in kept:
        groups[row['state']].append(row)
    print('states with 2 or more saved:', sum(len(rows) > 1 for rows in groups.values()), ' with 2 or more targets:', sum(len({row['target'] for row in rows}) > 1 for rows in groups.values()),
          ' with 2 or more commands:', sum(len({row['command'] for row in rows}) > 1 for rows in groups.values()))
    for command in ('view', 'place', 'push', 'grasp'):
        asked = [row for row in rows if row['command'] == command]
        idle = [row for row in asked if not row['success'] and any(words in str(row['why']) for words in NOTHING)]
        real, good = len(asked) - len(idle), [row for row in asked if row['success']]
        if not asked:
            continue
        late = [row for row in asked if not row['success'] and row not in idle and out_of_time(row)]
        print(f'\n{command}: {len(good)} of {real} ({100 * len(good) / max(1, real):.0f}%), {len({row["pile"] for row in good})} piles; nothing to do {len(idle)}; '
              f'ran out of time {len(late)}, planner failed {real - len(good) - len(late)}')
        for name in ('stage', 'differs', 'kind'):
            counts = Counter(row[name] for row in good)
            totals = Counter(row[name] for row in asked if row not in idle) if name != 'kind' else {}
            print(f'  {name}:', ', '.join(f'{key} {count}' + (f'/{totals[key]}' if totals else '') for key, count in sorted((totals or counts).items(), key=str) for count in [counts[key]]))
        print('  reach cm:', dict(sorted(Counter(int(row['reach_m'] * 50) * 2 for row in good).items())))
        if good:
            lengths = [row['tries'][-1].get('length_mm', 0.) for row in good]
            print(f"  hand's way mm: median {np.median(lengths):.0f}, 90% under {np.quantile(lengths, .9):.0f}; seconds of motion: median {np.median([row['seconds_long'] for row in good]):.1f}; computing s: median {np.median([row['seconds'] for row in asked]):.1f}")
        print('  failed:', dict(Counter(str(row['why'])[:60] for row in asked if not row['success'] and row not in idle and row not in late).most_common(9)))
        if args.lists:
            (args.out / 'lists').mkdir(exist_ok=True)
            (args.out / 'lists' / f'{command}.txt').write_text(''.join(row['saved'] + '\n' for row in good if row['saved']))


if __name__ == '__main__':
    sys.exit(main())
