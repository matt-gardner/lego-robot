"""Signed error by joint (plan minus correct answer) of any models on the guard's own turn scenes, same noises as in fast_mix2.Guards. GPU, no rendering, ~20 s a model. usage: signed_of.py NAME=WEIGHTS ..."""
import hashlib
import sys

import numpy as np
import torch

import fast_mix2 as f
import lie_probe as l


def main():
    tests = f.turn_rows()[2]
    seed = lambda r, d: int(hashlib.sha256(f"{r['pile']}/{r['scene']}/{d}".encode()).hexdigest()[:7], 16)
    for word in sys.argv[1:]:
        label, weights = word.split('=')
        loaded = f.load_entity_checkpoint(f.ROOT / 'outputs' / weights, 'mps')
        loaded[0].float().eval()
        st = loaded[2]
        for name, own in tests.items():
            rows, off, scenes = [r for scene in own for r in scene], [], []
            for low in range(0, len(rows), 16):
                some = rows[low:low + 16]
                with torch.no_grad():
                    chunks = l.ways(loaded, some, np.array([[seed(r, d) for d in range(2)] for r in some]), 'mps')
                for k, r in enumerate(some):
                    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])).astype(np.float32)
                    off.append(np.mean([(f.decode_actions(x, last, st) - f.encode_joints(r['wanted'], r['limits'])).mean(0) for x in chunks[:, k]], 0))
                    scenes.append(r['pile'])
            off, scenes = np.array(off), np.array(scenes)
            piles, rng = sorted(set(scenes)), np.random.default_rng(0)
            by = {p: off[scenes == p] for p in piles}
            draws = np.array([np.concatenate([by[p] for p in rng.choice(piles, len(piles))]).mean(0) for _ in range(2000)])
            print(label, name, len(rows), 'answers,', len(piles), 'piles | mean by joint', off.mean(0).round(2).tolist(), '| 95% over piles, shoulder', np.percentile(draws[:, 1], (2.5, 97.5)).round(2).tolist(), 'elbow', np.percentile(draws[:, 2], (2.5, 97.5)).round(2).tolist(), flush=True)
        del loaded
        torch.mps.empty_cache()


if __name__ == '__main__':
    main()
