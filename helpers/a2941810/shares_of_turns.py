"""What did a step of turn-mix-5 teach about turning, and what would other shares teach? The single windows as fast_mix2.py sorts them, only their numbers kept; one file at a time, CPU."""
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path
import pickle

import numpy as np

import quick


def main():
    held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
    barred, measure, rows = set(json.loads(Path('barred-piles.json').read_text())['barred']), quick.Quick(), []
    for name in 'shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old'.split():
        own = [r for r in pickle.loads(Path(name + '.pkl').read_bytes()) if r.get('wanted') is not None and r['need'] is not None and r['sample']['entity_box'].any(0)[7] and r['pile'] not in barred]
        first, way, drop, turn = measure([r['wanted'] for r in own], [r['applied'] for r in own])
        for r, does, f in zip(own, quick.kind(first, way, drop, turn), first):
            rows.append(dict(file=name, id=r['id'], pile=r['pile'], does=str(does), first=int(f), size=abs(np.degrees(r['wanted'][-1, 4] - r['applied'][4])), early=r['group'] == 'N early', height=float(measure.robot.hand(r['applied'])[2] * 1000)))
        del own
        gc.collect()
    asked, rows = [r for r in rows if held(r['pile'])], [r for r in rows if not held(r['pile']) and r['does'] != 'waits']
    middling = lambda r: 5 < r['size'] <= 20 and not 0 <= r['first'] < 15 and r['does'] not in ('waits', 'closed')
    groups = {'CLOSINGS': [r for r in rows if r['does'] == 'quick' and 0 <= r['first'] < 15], 'FASTS': [r for r in rows if r['does'] == 'quick' and not 0 <= r['first'] < 15], 'NEARS': [r for r in rows if not r['early'] and r['does'] != 'quick'], 'EARLYS': [r for r in rows if r['early'] and r['does'] != 'quick'], 'MIDDLES': [r for r in rows if middling(r)]}
    share = {}
    for name, own in groups.items():
        size = np.array([r['size'] for r in own])
        share[name] = np.array([(size <= 2).mean(), ((size > 2) & (size <= 5)).mean(), ((size > 5) & (size <= 20)).mean(), (size > 20).mean()])
        print(f'{name:9} {len(own):5} windows, {len({r["pile"] for r in own}):4} piles, {len({r["id"] for r in own}):4} recordings | up to 2 deg {share[name][0]:.0%}, 2-5 {share[name][1]:.0%}, 5-20 {share[name][2]:.0%}, over 20 {share[name][3]:.0%} | height of the hand, middle {np.median([r["height"] for r in own]):.0f} mm | from', dict(Counter(r['file'].split('-')[0] for r in own)))
    print('to ask, piles never taught:', sum(map(middling, asked)), 'on', len({r['pile'] for r in asked if middling(r)}), 'piles')
    for label, counts in {'mix-5': (8, 6, 2, 4, 0), 'round 7': (5, 5, 2, 4, 8)}.items():
        total = sum(c * share[n] for c, n in zip(counts, groups))
        print(label, dict(zip(groups, counts)), '-> single windows a step up to 2 / 2-5 / 5-20 / over 20 deg:', total.round(1).tolist(), '| MIDDLES each', round(counts[4] * 2234 / len(groups['MIDDLES']), 1), 'times, CLOSINGS', round(counts[0] * 2234 / len(groups['CLOSINGS']), 1))


if __name__ == '__main__':
    main()
