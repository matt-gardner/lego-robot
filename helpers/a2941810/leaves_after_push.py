"""The 'short' plans that leave with the hand still at the piece: do they push on first, and as far as is missing? Same plans as push_panel.py. usage: leaves_after_push.py NAME=WEIGHTS ..."""
import hashlib
import pickle
import sys

import numpy as np

import push_panel as p


def main():
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints

    rows = [r for r in pickle.loads(p.FILE.read_bytes()) if r['moment'] == p.MOMENTS[0]]
    for word in sys.argv[1:]:
        name, weights = word.split('=')
        loaded = load_entity_checkpoint(p.ROOT / 'outputs' / weights, 'mps')
        loaded[0].float().eval()
        s, decide, found = loaded[2], BatchPolicy(loaded, sizes=(16,)).decide, []
        with torch.no_grad():
            for low in range(0, len(rows), 16):
                some = rows[low:low + 16]
                for d in range(2):
                    for r, c in zip(some, decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['id']}/{r['frame']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]):
                        last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                        path = np.array([p.hand(j) for j in decode_joints(decode_actions(np.asarray(c, np.float32), last, s), r['limits'])])
                        up = path[:, 2] - np.minimum.accumulate(path[:, 2]) > .003
                        begins = int(np.flatnonzero(up)[0]) if up.any() else len(path) - 1
                        way = (r['piece'] - p.hand(r['told']))[:2]
                        found.append((r['state'], p.leaving_how(path, r['piece'], r['now']), begins, 1000 * float((path[begins] - path[0])[:2] @ way / np.linalg.norm(way)), 1000 * float(np.linalg.norm((path[begins] - path[0])[:2])), r['off_mm'], r['pile']))
        for state in ('short', 'done'):
            for kind in sorted({f[1] for f in found if f[0] == state}):
                own = [f for f in found if f[:2] == (state, kind)]
                print(name, state, kind, len(own), 'plans | lift after s', np.percentile([f[2] / 30 for f in own], [10, 50, 90]).round(2).tolist(), '| level before it: towards the piece, mm', np.percentile([f[3] for f in own], [10, 50, 90]).round(1).tolist(), 'in all', np.percentile([f[4] for f in own], [10, 50, 90]).round(1).tolist(), flush=True)
                if state == 'short' and kind != 'stays':
                    print('   (missing mm, towards mm, in all mm, lift s)', [(f[5], round(f[3], 1), round(f[4], 1), round(f[2] / 30, 2)) for f in own], flush=True)
        del loaded, decide
        torch.mps.empty_cache()


if __name__ == '__main__':
    main()
