"""Why do the taught two-goal states not come apart? 1. How far the plan moves the hand from the piece in 1.7 s, against the recording, for both goals. 2. The goal's told direction turned away from the piece's by 1, 2, 4, 8 times the taught difference: from where on does the plan react? 3. With --train: what the training itself is given for the two recordings of a state (told directions, answers). usage: why_goal.py WEIGHTS [--train]"""
import hashlib
import json
import pickle
import sys

import numpy as np
import torch

import push_panel as p
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints

W, ROOT = p.W, p.ROOT
rows = pickle.loads((W / 'two-goal-panel.pkl').read_bytes())
loaded = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[1], 'mps')
loaded[0].float().eval()
decide, statistics = BatchPolicy(loaded, sizes=(16,)).decide, loaded[2]
last = lambda r: (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
end = lambda c, r: 100 * (np.linalg.norm(p.hand(decode_joints(decode_actions(np.asarray(c, np.float32), last(r), statistics), r['limits'])[-1]) - r['piece']) - r['now'])  # cm: under 0 nearer the piece.


def plan(samples, rows, draws=4):
    out = []
    for low in range(0, len(rows), 16):
        some, both = rows[low:low + 16], []
        for d in range(draws):
            with torch.no_grad():
                chunks = decide([dict(s) for s in samples[low:low + 16]], [int(hashlib.sha256(f"{r['id']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
            both.append([end(c, r) for c, r in zip(chunks, some)])
        out += list(zip(*both))
    return np.array(out)


short, done = rows[::2], rows[1::2]
a, b = plan([r['sample'] for r in short], short), plan([r['sample'] for r in done], done)
taught = np.array([[end(np.asarray(r['sample']['actions']), r) for r in own] for own in (short, done)])
print('recorded answers in the sample, cm:', 'short', np.percentile(taught[0], [10, 50, 90]).round(1), 'done', np.percentile(taught[1], [10, 50, 90]).round(1))
print('plan, cm: goal short', np.percentile(a, [10, 25, 50, 75, 90]).round(1), '| goal done', np.percentile(b, [10, 25, 50, 75, 90]).round(1), '| done minus short, a state: middle', np.median(b.mean(1) - a.mean(1)).round(2), 'over 0 in', (b.mean(1) > a.mean(1)).mean().round(2), '| spread over the noise of one state', np.median(a.std(1)).round(1))
for times in (0, 1, 2, 4, 8):
    samples = []
    for r in short:
        s = dict(r['sample'])
        box = np.array(s['entity_box'], np.float32)
        goal, piece = box[0, :3].copy(), box[1, :3].copy()
        turned = piece + times * (goal - piece)
        box[0, :3] = turned / np.linalg.norm(turned)
        s['entity_box'] = torch.as_tensor(box) if isinstance(s['entity_box'], torch.Tensor) else box
        samples.append(s)
    moved = plan(samples, short, 2)
    angle = [np.degrees(np.arccos(np.clip(np.asarray(s['entity_box'])[0, :3] @ np.asarray(s['entity_box'])[1, :3], -1, 1))) for s in samples]
    print(f'goal direction {times} times as far from the piece: {np.median(angle):.1f} degrees | plan middle {np.median(moved):.1f} cm | comes back {(moved < -2).mean():.0%}, leaves {(moved > 2).mean():.0%}')
del loaded, decide
torch.mps.empty_cache()
if '--train' in sys.argv:
    from so101.control_model.rolling_resident import Snapshot
    import turns_live
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    found = json.loads((W / 'pairs.json').read_text())
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()
    make = lambda root: EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
    live = CorrectionBatches(ROOT / 'data/corrections' / found['set'] / 'sft', make, seed=0, workers=1, renderer={'samples': 256})
    try:
        for name in sorted(found['pairs'])[:6]:
            own = found['pairs'][name][0][:2]
            packets = live.packets(own)
            s = [x['sample'] for x in packets]
            print('\n', name, own)
            for k in s[0]:
                v = [np.asarray(x[k]) for x in s] if not isinstance(s[0][k], (str, list)) else None
                if v is not None and v[0].dtype.kind in 'fiub' and v[0].shape == v[1].shape:
                    print(f'   {k:28} {str(v[0].shape):18} differ at most {np.abs(v[0].astype(float) - v[1].astype(float)).max():.4f}')
            print('   told', *[np.asarray(x['entity_box'])[:2, :3].round(3).tolist() for x in s])
            for key, x in zip(own, s):
                acts = decode_joints(decode_actions(np.asarray(x['actions'], np.float32)[..., :6], (np.asarray(x['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32), statistics), rows[0]['limits'])
                print('   hand moves in the taught answer, cm', round(100 * float(np.linalg.norm(p.hand(acts[-1]) - p.hand(acts[0]))), 1))
    finally:
        live.close()
