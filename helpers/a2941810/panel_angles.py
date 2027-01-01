"""How well do the two told directions (goal: row 0, piece: row 1) separate done from short? A number of its own per state, and the best single cut. CPU."""
from pathlib import Path
import pickle

import numpy as np

rows = pickle.loads((Path(__file__).parent / 'push-panel.pkl').read_bytes())
for moment in ('at the piece', 'leaving', 'gone'):
    angle = {}
    for state in ('done', 'short'):
        own = [np.asarray(r['sample']['entity_box'], float) for r in rows if r['moment'] == moment and r['state'] == state]
        assert all(abs(np.linalg.norm(b[i, :3]) - 1) < .02 for b in own for i in (0, 1))
        angle[state] = np.array([np.degrees(np.arccos(np.clip(b[0, :3] @ b[1, :3] / np.linalg.norm(b[0, :3]) / np.linalg.norm(b[1, :3]), -1, 1))) for b in own])
    cuts = np.unique(np.concatenate(list(angle.values())))
    best = max((((angle['done'] <= c).mean() + (angle['short'] > c).mean()) / 2, c) for c in cuts)
    print(moment, '| degrees between the two directions, 10/50/90%:', {k: np.percentile(v, [10, 50, 90]).round(1).tolist() for k, v in angle.items()}, f'| best single cut {best[1]:.1f} degrees: right in {best[0]:.0%} | short larger than its own pair in {(angle["short"] > angle["done"]).mean():.0%}',
          '| pictures with a box of the piece', np.mean([np.asarray(r['sample']['entity_box'])[1, 7] > 0 for r in rows if r['moment'] == moment]).round(2), '| hand from piece cm', np.median([100 * r['now'] for r in rows if r['moment'] == moment]).round(1))
