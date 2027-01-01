"""One label for each failed push and place of the model's own attempts, by fixed rules on the courses of courses.py, with the moment it went wrong. Writes FOLDER-labels.json. usage: labels.py FOLDER [quiet]
A push, the first that fits:
 never moved          the piece moved under 10 mm in all
 worked away from it  the piece was nearer and ends more than 5 mm worse: 'pushed past' if it goes on beyond the goal along the way, else 'pushed aside or back'; wrong from the best moment on
 then, from the last real progress (2 mm) to the end:
 time ran out         under 2.5 s of it
 leaves and returns   the hand goes 12 cm away and comes back at least once; 'left for good' if it does not come back
 presses, stuck       touches the piece in most of it, slowly (under 10 mm/s at the median), the piece stays
 stands by            does not touch, slowly
 works without effect moves about at the piece, which stays"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

W, name = Path(__file__).parent, sys.argv[1]
rows, out = json.loads((W / f'{name}-courses.json').read_text()), []


def visits(away):
    """How often the hand goes 12 cm away, and how often it comes back to 7 cm after that."""
    gone, left, back = False, 0, 0
    for a in away:
        if not gone and a >= 120:
            gone, left = True, left + 1
        elif gone and a <= 70:
            gone, back = False, back + 1
    return left, back


for c in rows:
    if c['success']:
        continue
    t, off, along, aside, away, own, speed = (np.array(c[k], float) for k in ('t', 'off', 'along', 'aside', 'away', 'own', 'speed'))
    if c['command'] == 'push':
        best = int(off.argmin())
        touched = np.flatnonzero(own >= 0)
        since = int(touched[0]) if len(touched) else 0
        progress = int(np.flatnonzero(off <= off.min() + 2)[0])
        left, back = visits(away[since:])
        rest = slice(progress, len(t))
        left_after, back_after = visits(away[rest])
        moved = float(np.hypot(along, aside).max())
        if moved < 10:
            label, wrong = 'never moved', float(t[since])
        elif off[-1] - off[best] > 5:
            label = 'pushed past' if along[-1] - along[best] > abs(aside[-1] - aside[best]) and along[-1] > c['need_mm'] else 'pushed aside or back'
            wrong = float(t[best])
        else:
            wrong, waited = float(t[progress]), t[-1] - t[progress]
            label = ('time ran out' if waited < 2.5 else ('leaves and returns' if back_after else 'left for good') if left_after else
                     'presses, stuck' if (own[rest] >= 0).mean() > .5 and np.median(speed[rest]) < 10 else 'stands by' if np.median(speed[rest]) < 10 else 'works without effect')
        after = np.array([[p['piece_then'] - p['piece_now'], p['length']] for p in c['plans'] if p['t'] >= t[-1] - 5])
        out.append(dict(attempt=c['attempt'], start=c['start'], command='push', label=label, wrong_at_s=round(wrong, 2), ends_s=float(t[-1]), limit_s=c['limit_s'], need=round(c['need_mm']), off_end=float(off[-1]), off_best=float(off[best]), touch_s=float(t[since]), after_s=round(float(t[-1]) - wrong, 1), left=left, back=back,
                        touching_after=round(float((own[int(np.searchsorted(t, wrong)):] >= 0).mean()), 2), speed_after=float(np.median(speed[int(np.searchsorted(t, wrong)):])), tip_end=c['tip'][-1], last5_plans_leave=round(float((after[:, 0] > 60).mean()), 2) if len(after) else None, last5_plan_way=round(float(np.median(after[:, 1]))) if len(after) else None, pieces=c['pieces']))
    else:
        lift = np.array(c['lift'], float)
        best = int(lift.argmax())
        high = np.flatnonzero(lift > 10)
        never = c['furthest'] == 'never touched the piece'
        if c['progress'].get('most_lift_mm', 0) < 5 and not len(high):
            label, wrong = 'never touched' if never else 'never lifted', float(t[0] if never else t[int(np.flatnonzero(own >= 0)[0])] if (own >= 0).any() else t[0])
        else:
            last = int(high[-1]) if len(high) else best
            held = own[max(0, last - 5):last + 1]
            down = last < len(t) - 5
            label = 'still in the hand' if not down else 'put down off target' if off[last] <= 40 else 'dropped on the way'
            wrong = float(t[last])
        out.append(dict(attempt=c['attempt'], start=c['start'], command='place', label=label, wrong_at_s=round(wrong, 2), ends_s=float(t[-1]), limit_s=c['limit_s'], need=round(c['need_mm']), off_end=float(off[-1]), off_best=float(off.min()), most_lift=float(lift.max()), pieces=c['pieces']))
(W / f'{name}-labels.json').write_text(json.dumps(out, indent=1))
for command in ('push', 'place'):
    print(name, command, dict(Counter(x['label'] for x in out if x['command'] == command).most_common()))
if len(sys.argv) < 3:
    for x in sorted((x for x in out if x['command'] == 'push'), key=lambda x: (x['label'], x['off_end'])):
        print(f"  {x['label']:21s} {x['start'][:9]} off {x['off_end']:4.0f} best {x['off_best']:4.0f} need {x['need']:4d} | wrong at {x['wrong_at_s']:5.1f} of {x['ends_s']:5.1f}s (limit {x['limit_s']:.0f}) | left {x['left']} back {x['back']} | after: touching {x['touching_after']:.2f} speed {x['speed_after']:3.0f} | last 5 s: plans leave {x['last5_plans_leave']} way {x['last5_plan_way']}")
    for x in sorted((x for x in out if x['command'] == 'place'), key=lambda x: x['label']):
        print(f"  {x['label']:21s} {x['start'][:9]} off {x['off_end']:4.0f} best {x['off_best']:4.0f} need {x['need']:4d} lift {x['most_lift']:3.0f} | wrong at {x['wrong_at_s']:5.1f} of {x['ends_s']:5.1f}s")
    good = [c for c in rows if c['success'] and c['command'] == 'push']
    first = [next((t for t, o in zip(c['t'], c['own']) if o >= 0), np.nan) for c in good]
    print('good pushes: first touch to the end, s 10/50/90%', np.nanpercentile([c['t'][-1] - f for c, f in zip(good, first)], [10, 50, 90]).round(1), '| limit', np.percentile([c['limit_s'] for c in good], [10, 50, 90]).round(0), '| failed ones: touch to the end', np.percentile([x['ends_s'] - x['touch_s'] for x in out if x['command'] == 'push'], [10, 50, 90]).round(1))
