"""What the big run draws from the corrections, with and without a drop list, by the trainer's own drawing over all its steps: shares per command, and how often one recording comes up. CPU, nothing is written.
usage: draw_shares.py SET [DROP-LIST.txt ...]      traj_<id> per line; no list: the set as it is"""
from collections import Counter
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-mask/src')]
import numpy as np
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

STEPS, PER = 2000, 32  # As staged for big-run-from-mask: 4 groups, 2 turned scenes, closing 0.2, 0.8 at the decision, half from the newest.
snap = Snapshot(ROOT / 'data/corrections' / sys.argv[1] / 'sft')
out = {line.strip().split('/')[-1] for path in sys.argv[2:] for line in Path(path).read_text().splitlines() if line.strip()}
if 'FULL' in os.environ:
    snap.view.report['full_from'] = int(os.environ['FULL'])
print('set', snap.revision[:12], '| listed', len(out), '| full share from', snap.view.report.get('full_from', 1))


def show(title):
    entries, rows = snap.view.report['corrections'], snap.view.report['recordings']
    w = CorrectionWindows(snap, seed=61000, at_decision=.8, groups=4, closing=.2, turned=2, newest=.5)
    drawn, command, kinds, same, moments, sets = (Counter() for _ in range(6))
    for _ in range(STEPS):
        for key in w.draw(PER):
            rid = snap.segments[snap.data[key][2]][0]['recording_id']
            drawn[rid] += 1
            same[key] += 1
            moments[w.command[key], entries[rid]['moment']] += 1
            sets[str(entries[rid].get('newest', 'older'))] += 1
            command[w.command[key]] += 1
            kinds[w.command[key], str(entries[rid].get('newest', 'older'))] += 1
    print(f'\n{title}: {len(rows)} recordings, {sum(drawn.values())} windows in {STEPS} steps, {len(drawn)} recordings come up')
    for name in ('grasp', 'place', 'push', 'view'):
        own = np.array([drawn[rid] for rid, row in rows.items() if row['command'] == name])
        print(f'  {name:6} {command[name] / sum(command.values()):6.1%} of the windows | {len(own):6} recordings, drawn on average {own.mean():5.2f} times; middle {np.median(own):.0f}, 95 of 100 at most {np.percentile(own, 95):.0f}, 99 at most {np.percentile(own, 99):.0f}, most {own.max()}; over 20 times: {(own > 20).sum()}')
    often = Counter()
    for (name, kind), n in kinds.items():
        size = sum(row['command'] == name and str(entries[rid].get('newest', 'older')) == kind for rid, row in rows.items())
        often[f'{name} {kind} ({size})'] = round(n / size, 1)
    print('  most often per recording, by set:', often.most_common(8))
    print('  the same window again:', {f'over {n} times': f'{sum(v for v in same.values() if v > n) / sum(same.values()):.1%} of all' for n in (20, 50, 100)}, 'most', max(same.values()))
    print('  moments:', {f'{c} {m}': f'{v / sum(moments.values()):.1%}' for (c, m), v in sorted(moments.items())})
    print('  sets:', {k: f'{v / sum(sets.values()):.1%}' for k, v in sets.most_common()})


show('AS IT IS')
if out:
    names = {rid: row['trajectory'].split('/')[1] for rid, row in snap.view.report['recordings'].items()}
    assert not out - set(names.values()), 'not in the set'
    gone = {rid for rid, name in names.items() if name in out}
    report = snap.view.report
    for part in ('recordings', 'corrections'):
        report[part] = {rid: value for rid, value in report[part].items() if rid not in gone}
    report['set_weights'] = {k: v for k, v in (report.get('set_weights') or {}).items() if k in {entry.get('newest') for entry in report['corrections'].values()}}
    snap.data = {key: value for key, value in snap.data.items() if snap.segments[value[2]][0]['recording_id'] not in gone}
    show('WITHOUT THE LISTED')
