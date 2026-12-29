"""Held-up hands: what holds them, how many the planner solves, what its answer does first, and what training holds already for hands that touch something. usage: held_report.py DATA OUT.json ROUND [ROUND ...]

Held up: the hand stands and its order lies at least own_attempts.UNDER lower. Read from other-commands/dagger-N/before-lift-held (these) and before-lift (what training has: only those in use.txt), after held-only.sh and next_set_audit.py into results/dagger-N-held-only.
First half second: millimetres up, level way, degrees of turn of the hand, change of the jaws in degrees (minus closes); and when it begins to close.
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.grasp_continuation import turn_between

E = Path('/mnt/data/lego-planner-takeover')


def first(arm, folder):
    with np.load(Path(folder) / 'motion.npz') as motion:
        joints, phases = motion['tick_joint_positions_rad'].astype(float), motion['tick_phase']
    begin = json.loads((Path(folder) / 'trajectory.json').read_text())['correction']['decision_tick']
    closes = np.flatnonzero(phases[begin:] == 'close')
    a, b = (arm.site(joints[min(k, len(joints) - 1)]) for k in (begin, begin + 250))
    sites = np.array([arm.site(q)[2] for q in joints[begin:begin + 251:10]])
    return dict(up_mm=round(float(b[2] - a[2]) * 1e3, 1), most_up_mm=round(float(sites.max() - a[2]) * 1e3, 1), level_mm=round(float(np.linalg.norm(b[:2] - a[:2])) * 1e3, 1), turn_deg=round(math.degrees(turn_between(a[3:], b[3:])), 1),
                jaw_deg=round(math.degrees(joints[min(begin + 250, len(joints) - 1)][5] - joints[begin][5]), 1), closes_s=round(int(closes[0]) * .002, 2) if len(closes) else None)


def on(note, target):
    """What the arm touches: the told piece, neighbours, the table."""
    contacts = {int(piece) for _, piece in note.get('contacts', ())} or set(note.get('touches', ()))
    return ' + '.join(name for name, there in (('told piece', target in contacts), ('neighbour', any(piece not in (target, -1) for piece in contacts)), ('table', -1 in contacts)) if there) or 'nothing'


def read(arm, folder, results):
    used = {line.split()[0] for line in (results / 'use.txt').read_text().splitlines() if line.strip()} if (results / 'use.txt').exists() else set()
    audited = {row['id']: row for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines())} if (results / 'rows.jsonl').exists() else {}
    by_state = {key.split('-correction-')[1].rsplit('-', 2)[0]: key for key in audited}
    rows = []
    for path in sorted((folder / 'states').glob('*.json')):
        doc = json.loads(path.read_text())
        for note in doc.get('left_moments', ()):
            rows.append(dict(id=path.stem, left=note['why'], note=note))
        for state in doc.get('states', ()):
            note, key = state['miss'], by_state.get(state['id'])
            tries = [one for row in state['rows'] for one in row['tries']]
            row = dict(id=state['id'], made=state['made'], note=note, on=on(note, state['own'][1]), success=any(one['success'] for one in tries), why=str(tries[-1].get('why')) if tries else 'no try', recording=key, used=key in used, named=audited[key]['named'] if key else None)
            if key:
                row.update(first(arm, audited[key]['folder']), kind=audited[key]['kind'])
            rows.append(row)
    return rows


def table(name, rows):
    print(name)
    for what in sorted({row['on'] for row in rows}, key=lambda what: -sum(row['on'] == what for row in rows)):
        some = [row for row in rows if row['on'] == what]
        good = [row for row in some if row['used']]
        line = f'  {what:32} {len(some):3} moments, solved {sum(row["success"] for row in some):3}, passed the audit {len(good):3}'
        if good:
            middle = lambda key: np.median([row[key] for row in good])
            line += f" | first 0.5 s, middle: up {middle('up_mm'):5.1f} mm (most {middle('most_up_mm'):.1f}), level {middle('level_mm'):4.1f} mm, turn {middle('turn_deg'):4.1f} deg, jaws {middle('jaw_deg'):5.1f} deg; closes after {np.median([row['closes_s'] for row in good if row['closes_s'] is not None]):.2f} s; {dict(Counter(row['kind'] for row in good))}"
        print(line)


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    demo_recorder.engine(wheels=data / 'engine')
    arm, held, taught = planner.Arm(str(data / 'robot' / ROBOT)), [], []
    for number in sys.argv[3:]:
        folder = E / 'other-commands' / f'dagger-{number}'
        held += [dict(row, round=number) for row in read(arm, folder / 'before-lift-held', E / 'results' / f'dagger-{number}-held-only')]
        taught += [dict(row, round=number) for row in read(arm, folder / 'before-lift', E / 'results' / f'dagger-{number}') if row.get('used')]
    out.write_text(json.dumps(dict(held=held, taught=taught), indent=1))
    asked = [row for row in held if 'left' not in row]
    print(len(held), 'moments;', len(asked), 'asked; not asked:', dict(Counter(row['left'] for row in held if 'left' in row)))
    print('solved', sum(row['success'] for row in asked), '; passed the audit', sum(row['used'] for row in asked), '; not solved because:', Counter(row['why'].split('{')[0][:60] for row in asked if not row['success']).most_common(8))
    print('named by the audit:', Counter(name for row in asked for name in row['named'] or ()).most_common(8))
    table('HELD UP', asked)
    table('IN TRAINING, by what the hand touches at the start', taught)
    for name, some in (('held up', [row for row in asked if row['used']]), ('taught, touches a piece', [row for row in taught if row['on'] != 'nothing']), ('taught, touches nothing, under 15 mm from closing height', [row for row in taught if row['on'] == 'nothing' and row['note']['beside_mm'] < 25])):
        if some:
            up = np.array([row['most_up_mm'] for row in some])
            print(f'{name}: {len(some)}; rises over 5 mm in the first 0.5 s: {np.mean(up > 5):.0%}, over 10 mm {np.mean(up > 10):.0%}; order below the hand, 10/50/90%: {np.percentile([row["note"]["order_under_mm"] for row in some], [10, 50, 90]).round(1)} mm; closes within 0.5 s {np.mean([row["closes_s"] is not None and row["closes_s"] < .5 for row in some]):.0%}')


if __name__ == '__main__':
    main()
