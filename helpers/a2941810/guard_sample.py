"""What are the 120 windows of the guard 'turns of 5 to 20 degrees' (fast_mix2.py, never taught), against those of fit_check.py? Only facts of the recordings, no model. One file at a time, CPU."""
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

import quick

FILES = 'turning-turns-round9 early-turns-round9 turning-turns-replace-2 early-turns-replace-2 turning-round8 turning-round5 turning-round6 turning-new turning-old shut-turns-replace early-turns-replace shut-turns-round8 early-turns-round8 shut-round6 shut-round5 shut-new shut-old near-old near-new near-round5 near-round6 mid-round5 early-round6 early-round5 early-new early-old'.split()


def main():
    held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
    asked, measure, own = set(json.loads(Path('/Volumes/App Storage/lego-robot/planner/results/turn-data/guard-piles-short-60.json').read_text())['piles']), quick.Quick(), []
    barred = set(json.loads(Path('barred-piles.json').read_text())['barred'])
    for name in FILES:
        rows = [r for r in pickle.loads(Path(name + '.pkl').read_bytes()) if r['need'] is not None and r['sample']['entity_box'].any(0)[7] and r['pile'] not in asked and held(r['pile'])]
        if rows:
            first, way, drop, turn = measure([r['wanted'] for r in rows], [r['applied'] for r in rows])
            for r, does, f, w, d in zip(rows, quick.kind(first, way, drop, turn), first, way, drop):
                full = np.degrees(r['wanted'][-1, 4] - r['applied'][4])
                if 5 < abs(full) <= 20 and not 0 <= f < 15 and does not in ('waits', 'closed'):
                    box = np.asarray(r['sample']['entity_box'])[:, :4]
                    own.append(dict(file=name, pile=r['pile'], barred=r['pile'] in barred, full=full, need=r['need'], z=float(measure.robot.hand(r['applied'])[2] * 1000), first=int(f), does=str(does), mask=float(np.asarray(r['sample']['entity_visibility']).max()), box=box.round(2).tolist()))
        del rows
        gc.collect()
    guard = [own[i] for i in np.random.default_rng(8).permutation(len(own))[:120]]
    fits = [r for r in own if r['file'] in ('turning-turns-round9', 'turning-round5', 'turning-round6', 'turning-new') and not r['barred']]
    for name, some in (('guard', guard), ('fit_check', fits)):
        print(name, len(some), 'windows', len({r['pile'] for r in some}), 'piles, barred', sum(r['barred'] for r in some), '|', dict(Counter(r['file'].split('-')[0] + (' old' if 'old' in r['file'] else '') for r in some)))
        print('   height', np.percentile([r['z'] for r in some], (10, 50, 90)).round().tolist(), '| planner turns by, middle', np.median([abs(r['full']) for r in some]).round(1), '| sign equals the sign of the whole need', round(np.mean([r['full'] * r['need'] > 0 for r in some]), 2), '| closes from row', np.percentile([r['first'] for r in some], (10, 50, 90)).round().tolist(), dict(Counter(r['does'] for r in some)))
    Path('guard-sample.json').write_text(json.dumps(guard))


if __name__ == '__main__':
    main()
