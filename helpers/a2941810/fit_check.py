"""Does a model make the turns of 5 to 20 degrees on windows it was TAUGHT, and on piles it never saw? Same measure as the guard in fast_mix2.py, both groups from the same files. GPU, under a minute. No score.
usage: fit_check.py WEIGHTS-BELOW-OUTPUTS ... [N=160]"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import lie_probe as l
import quick
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.trajectory_data import decode_actions, decode_joints


def main():
    held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
    barred, measure, groups = set(json.loads(Path('barred-piles.json').read_text())['barred']), quick.Quick(), {'taught': [], 'never seen': []}
    for file in ('turning-turns-round9.pkl', 'turning-round5.pkl', 'turning-round6.pkl', 'turning-new.pkl'):
        rows = [r for r in pickle.loads(Path(file).read_bytes()) if r['need'] is not None and r['sample']['entity_box'].any(0)[7] and r['pile'] not in barred]
        first, way, drop, turn = measure([r['wanted'] for r in rows], [r['applied'] for r in rows])
        for r, does, f in zip(rows, quick.kind(first, way, drop, turn), first):
            size = abs(np.degrees(r['wanted'][-1, 4] - r['applied'][4]))
            if 5 < size <= 20 and not 0 <= f < 15 and does not in ('waits', 'closed'):
                groups['never seen' if held(r['pile']) else 'taught'].append(r)
    count = int(os.environ.get('N', 160))
    groups = {name: [own[i] for i in np.random.default_rng(3).permutation(len(own))[:count]] for name, own in groups.items()}
    for weights in sys.argv[1:]:
        loaded = load_entity_checkpoint(l.ROOT / 'outputs' / weights, 'mps')
        loaded[0].float().eval()
        st = loaded[2]
        for name, rows in groups.items():
            made, theirs = [], np.degrees([r['wanted'][-1, 4] - r['applied'][4] for r in rows])
            for low in range(0, len(rows), 16):
                some = rows[low:low + 16]
                chunks = l.ways(loaded, some, np.array([[int(hashlib.sha256(f"{r['id']}/{r['tick']}/{d}".encode()).hexdigest()[:7], 16) for d in range(2)] for r in some]), 'mps')
                for k, r in enumerate(some):
                    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])).astype(np.float32)
                    made.append(np.mean([np.degrees(decode_joints(decode_actions(x, last, st), r['limits'])[-1, 4] - r['applied'][4]) for x in chunks[:, k]]))
            made, piles = np.array(made), np.array([r['pile'] for r in rows])
            names, rng = sorted(set(piles)), np.random.default_rng(0)
            draws = [np.concatenate([np.flatnonzero(piles == p) for p in rng.choice(names, len(names))]) for _ in range(1000)]
            slope = lambda i: np.dot(made[i], theirs[i]) / np.dot(theirs[i], theirs[i])
            low, high = np.percentile([slope(i) for i in draws], (2.5, 97.5))
            print(f'{weights.split("/")[0]:12} {name:11} {len(rows)} windows, {len(names)} piles | slope {slope(np.arange(len(rows))):.2f} ({low:.2f} to {high:.2f}) | right way {(made * theirs > 0).mean():.0%} | left {np.abs(theirs - made).mean():.1f} deg of {np.abs(theirs).mean():.1f}', flush=True)
        del loaded


if __name__ == '__main__':
    main()
