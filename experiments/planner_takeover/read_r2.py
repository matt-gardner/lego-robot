"""R2 against the winner and its control: roll near the piece, closing, by kind of start. usage: read_r2.py HANDS_ALL.json HANDS_R2.json"""
import json, sys
from collections import defaultdict
import numpy as np
rows = [r for f in sys.argv[1:] for r in json.load(open(f))]
names = ['clean-exact', 'clean-control', 'dagger1-exact', 'dagger2-exact']
runs = {n: {(r['start'], r['repeat']): r for r in rows if r['run'] == n} for n in names}
med = lambda v: '-' if not len(v) else '/'.join(f'{x:.1f}' for x in np.percentile(v, [25, 50, 75]))
keys = set.intersection(*(set(run) for run in runs.values()))
a, c, b = runs['clean-exact'], runs['clean-control'], runs['dagger2-exact']
lost, won = [k for k in keys if a[k]['success'] and not b[k]['success']], [k for k in keys if b[k]['success'] and not a[k]['success']]
print(len(keys), 'pairs; lost', len(lost), 'of these the control also lost', sum(not c[k]['success'] for k in lost), '; won', len(won), 'of these the control also won', sum(c[k]['success'] for k in won))
print('winner against control: lost', sum(a[k]['success'] and not c[k]['success'] for k in keys), 'won', sum(c[k]['success'] and not a[k]['success'] for k in keys), '; control against R2: lost', sum(c[k]['success'] and not b[k]['success'] for k in keys), 'won', sum(b[k]['success'] and not c[k]['success'] for k in keys))
kinds = sorted({a[k]['kind'] for k in keys})
print('by kind', {q: [sum(run[k]['success'] for k in keys if a[k]['kind'] == q) for run in runs.values()] + [sum(a[k]['kind'] == q for k in keys)] for q in kinds}, 'order', names)
rng = np.random.default_rng(1)
starts = sorted({k[0] for k in keys})
diff = {s: sum(int(b[k]['success']) - (int(a[k]['success']) + int(c[k]['success'])) / 2 for k in keys if k[0] == s) for s in starts}
draw = [sum(diff[starts[i]] for i in rng.integers(len(starts), size=len(starts))) for _ in range(4000)]
print('R2 minus mean of both winner runs', sum(diff.values()), '95% by drawing starts', np.percentile(draw, [2.5, 97.5]))
near = lambda h: h and h['level'] <= 15 and h['high'] <= 15
for title, some in (('ALL', keys), ('LOST', lost), ('WON', won)) + tuple((q, [k for k in keys if a[k]['kind'] == q]) for q in kinds):
    print('\n==', title, len(some))
    for n, run in runs.items():
        R = [run[k] for k in some]
        first = [next((p for p in r['plans'] if near(p['hand'])), None) for r in R]
        first = [p for p in first if p]
        right = [p for r in R for p in r['plans'] if near(p['hand']) and p['hand']['turn'] <= 15]
        turn = [abs(p['roll_to'] - p['roll']) for p in right]
        worse = [p['aim']['turn'] - p['hand']['turn'] for p in right if p['aim']]
        per = [np.mean([abs(p['roll_to'] - p['roll']) for p in r['plans'] if near(p['hand']) and p['hand']['turn'] <= 15] or [np.nan]) for r in R]
        per = [x for x in per if x == x]
        moved = [sum(abs(y['roll'] - x['roll']) for x, y in zip(r['plans'], r['plans'][1:])) for r in R]
        back = []
        for r in R:
            s = [np.sign(y['roll'] - x['roll']) for x, y in zip(r['plans'], r['plans'][1:]) if abs(y['roll'] - x['roll']) > 5]
            back.append(sum(x != y for x, y in zip(s, s[1:])))
        at = [r['at_close'] for r in R if r['at_close']]
        print(f"{n:14} won {sum(r['success'] for r in R):3}; first near {len(first)}, closes {np.mean([p['shuts'] is not None for p in first] or [0]):.0%}, turn error {med([p['hand']['turn'] for p in first])} | hand right: {len(right)} plans, turn planned {med(turn)} (mean per attempt {med(per)}), aim worse than hand by over 5 deg {np.mean(np.array(worse) > 5) if worse else 0:.0%}, better {np.mean(np.array(worse) < -5) if worse else 0:.0%} | roll until closing {med(moved)}, 2+ reversals {np.mean([x >= 2 for x in back]):.0%} | closes {sum(r['closings'] > 0 for r in R)}, after {med([r['first_close'] for r in R if r['closings']])} s, level {med([x['level'] for x in at])} high {med([x['high'] for x in at])} turn {med([x['turn'] for x in at])}, over 15 deg {np.mean([x['turn'] > 15 for x in at] or [0]):.0%}")
