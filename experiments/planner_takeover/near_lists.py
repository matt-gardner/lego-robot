"""Lists of decisions from compare_runs.py --hands-only. usage: near_lists.py RESULTS_DIR HANDS.json [HANDS.json ...]

near-right-play.json      {run: {attempt: [decision, ...]}}: every decision before the first closing with the hand at most 15 mm beside and 15 mm above the nearest fitting grasp and turned at most 15 degrees
hands-play-<n>.json, first-approach-play.json    for runs "dagger-<n>": as from --near-only, cut at the first approach; files that are there stay as they are
"""
import json
from pathlib import Path
import sys

from first_approach import near

TURN = 15.


def main():
    folder, right, firsts = Path(sys.argv[1]), {}, {}
    known = folder / 'first-approach-play.json'
    if known.exists():
        firsts = json.loads(known.read_text())
    rows = [row for name in sys.argv[2:] for row in json.loads(Path(name).read_text())]
    for run in sorted({row['run'] for row in rows}):
        some = [row for row in rows if row['run'] == run]
        found = {row['attempt']: [k for k, look in enumerate(row['plans']) if near(dict(plans=[look])) is not None and look['hand']['turn'] <= TURN] for row in some}
        right[run] = {key: value for key, value in found.items() if value}
        own = [row for row in some if row['attempt'] in right[run]]
        looks = [row['plans'][k] for row in own for k in right[run][row['attempt']]]
        print(f"{run}: {len(some)} attempts, {len(right[run])} with such decisions, {len(looks)} decisions from {len({row['pile'] for row in own})} piles; the player's own plan closes at {sum(look['shuts'] is not None for look in looks)}")
        first = {row['attempt']: near(row) for row in some}
        if run in firsts:
            shared = [key for key in first if key in firsts[run] or first[key] is not None]
            print('  first approaches as in the list already there:', sum(first[key] == firsts[run].get(key) for key in shared), 'of', len(shared))
            continue
        firsts[run], cut = {key: k for key, k in first.items() if k is not None}, []
        for row in some:
            plans = row['plans'] if first[row['attempt']] is None else row['plans'][:first[row['attempt']] + 1]
            hands = [look['hand'] for look in plans if look['hand']]
            cut.append(dict(row, plans=plans, nearest=plans[-1]['hand'] if first[row['attempt']] is not None else min(hands, key=lambda at: at['away']) if hands else None))
        (folder / f"hands-play-{run.rpartition('-')[2]}.json").write_text(json.dumps(cut))
        print(f'  first approaches: {len(firsts[run])}, turned up to {TURN:.0f} degrees', sum(row['plans'][-1]['hand']['turn'] <= TURN for row in cut if row['attempt'] in firsts[run]))
    (folder / 'near-right-play.json').write_text(json.dumps(right, indent=0))
    known.write_text(json.dumps(firsts, indent=0))


if __name__ == '__main__':
    main()
