"""The step-500 / step-1,000 probes on states rendered before; same noise draws as for k and s1000. Runs beside the training, no renderer. usage: probe2.py NAME=WEIGHTS   (writes probe2/NAME.npz; stops at near_stop)"""
import json, os, pickle, sys, time
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
import torch
from torch.utils.data import default_collate
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions
W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT']); (W / 'probe2').mkdir(exist_ok=True)
torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())


def turned(box):
    """The outline turned by a quarter about the line of sight, as in turn.py."""
    b = box.numpy().astype(float); d = b[[0, 1, 5]] / np.linalg.norm(b[[0, 1, 5]]); total = 2 * b[2]; two = total - b[6]
    S = np.array([[two / 2 + b[3], b[4], b[7]], [b[4], two / 2 - b[3], b[8]], [b[7], b[8], b[6]]]); K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]]); R = np.outer(d, d) + K; S = R @ S @ R.T
    return torch.tensor([b[0], b[1], b[2], (S[0, 0] - S[1, 1]) / 2, S[0, 1], b[5], S[2, 2], S[0, 2], S[1, 2]], dtype=box.dtype)


sets = {'near': pickle.loads((W / 'near/rendered.pkl').read_bytes())['eval']['samples'], **{s: pickle.loads((W / s / 'rendered.pkl').read_bytes())[s]['samples'] for s in ('close', 'closemore')}, 'turn': pickle.loads((W / 'turn/rendered.pkl').read_bytes())['eval']['samples']}
for name, where in (a.split('=') for a in sys.argv[1:]):
    policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps'); policy.float().eval(); found = {}
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for part, draws in (('near', (0, 1, 2, 3)), ('close', (0, 1, 2, 3)), ('closemore', (0, 1, 2, 3)), ('turn', (0, 1, 'box'))):
            S = sets[part]
            for d in draws:
                rows, want = [], []
                for low in range(0, len(S), 16):
                    if (W / 'near_stop').exists(): raise SystemExit('stopped')
                    some = [dict(s) for s in S[low:low + 16]]
                    if d == 'box':
                        for s in some: j = [r == 'object' for r in s['roles']].index(True); s['entity_box'] = s['entity_box'].clone(); s['entity_box'][j] = turned(s['entity_box'][j])
                    b = default_collate(some); b['images'] = b['images'].float().div_(255); last = b['history_action'].numpy()[:, -1] * st['action_std'] + st['action_mean']
                    c = supervised_batch_losses(policy, b, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[961000 + (0 if d == 'box' else d)] * len(some), sample_actions=True)
                    rows.append(decode_actions(c.float().cpu().numpy(), last, st)); want.append(decode_actions(b['actions'].numpy()[..., :6], last, st))
                found[f'{part}:{d}'] = np.concatenate(rows); found[f'{part}:want'] = np.concatenate(want); print(time.strftime('%T'), name, part, d, flush=True)
    np.savez(W / f'probe2/{name}.npz', **found); print(time.strftime('%T'), name, 'PROBE DONE', flush=True)
