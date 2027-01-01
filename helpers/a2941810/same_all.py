"""The answers fast_mix2 teaches against the ones the real trainer makes for the very same windows, all rows of a file that holds both, every joint. CPU. usage: same_all.py ROWS.pkl...      Ends with 1 if any window differs by 0.5 degrees or more in the middle of its rows."""
import json
import pickle
import sys

import numpy as np

import fast_mix2 as f
import lie_probe as l

st = json.loads((l.ROOT / 'outputs' / l.WINNER / 'metadata.json').read_text())['normalization']
bad = 0
for file in sys.argv[1:]:
    rows = [r for r in pickle.loads(open(file, 'rb').read()) if r.get('wanted') is not None and 'trainer_actions' in r]
    if not rows:
        print(file, 'holds no answers of the trainer')
        continue
    off = []
    for r in rows:
        r.setdefault('number', 0)
        last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])).astype(np.float32)
        off.append(f.decode_actions(f.turn_sample(r, st)['actions'][..., :6], last, st) - f.decode_actions(r['trainer_actions'][..., :6], last, st))
    off = np.array(off)
    each = np.median(np.abs(off), 1)
    bad += int((each[:, :5] >= .5).any(1).sum())
    print(file, len(rows), {g: sum(r['group'] == g for r in rows) for g in {r['group'] for r in rows}}, '| mean by joint', off.mean((0, 1)).round(3).tolist(), '| largest middle difference of a window', each.max(0).round(2).tolist(), '| largest single row', np.abs(off).max((0, 1)).round(2).tolist())
print('SAME' if not bad else f'{bad} WINDOWS DIFFER')
sys.exit(bool(bad))
