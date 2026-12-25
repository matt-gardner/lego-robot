"""How many asked grasps ran out of physics time, by pieces in the pile. usage: timeouts.py WORK"""
from collections import defaultdict
import json
from pathlib import Path
import sys

work, data = Path(sys.argv[1]), Path('/mnt/dockyard/lego-robot-data/data/piles')
sizes, SPANS = {}, ((0, 25), (25, 50), (50, 75), (75, 100), (100, 999))


def pieces(pile):
    if pile not in sizes:
        doc = json.loads((data / pile / 'pile.json').read_text())
        sizes[pile] = len(doc['final_poses_xyzwxyz'])
    return sizes[pile]


def outcome(success, why):
    return 'worked' if success else 'time' if 'too slow' in (why or '') else 'no plan' if (why or '').startswith('no plan') else 'failed'


def table(name, rows):
    count = defaultdict(lambda: defaultdict(int))
    for pile, result in rows:
        n = pieces(pile)
        for span in (next(s for s in SPANS if s[0] <= n < s[1]), 'all'):
            count[span][result] += 1
    print(name)
    for span in (*SPANS, 'all'):
        c = count[span]
        total, bad = sum(c.values()), c['time'] + c['failed'] + c['no plan']
        if total:
            print(f"  {str(span):10s} asked {total:5d} worked {c['worked']:5d} failed {c['failed']:4d} no plan {c['no plan']:4d} TIME {c['time']:4d} = {100 * c['time'] / total:4.1f}% of asked, {100 * c['time'] / max(1, bad):4.0f}% of not worked")


for part in ('ot1', 'ot2', 'ot3', 'otrec', 'oteval', 'oteval2', 'oteval3'):
    rows = [(state['pile'], outcome(a['success'], a['why'])) for path in (work / part / 'states').glob('*.json') for state in json.loads(path.read_text()) for a in state.get('asked', ())]
    if rows:
        table(part, rows)
for part in ('r1', 'r2', 'r3'):
    rows = []
    for path in (work / part / 'decisions').glob('*.json'):
        doc = json.loads(path.read_text())
        for row in doc['decisions']:
            slow = any('too slow' in (t['why'] or '') for t in row['tries'])
            rows.append((doc['attempt']['recording'].split('/')[0], 'worked' if row['success'] else 'time' if slow else outcome(False, row['why'])))
    table(part, rows)
