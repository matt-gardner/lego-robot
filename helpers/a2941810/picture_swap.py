"""How much does the plan hang on the picture? The same 780 states and swaps as turn.py, only the own and the swapped picture. usage: picture_swap.py NAME=WEIGHTS...   (one set of weights at a time; stops at rollouts_off)"""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.off_path import robot_of
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
kept = pickle.loads((W / 'turn/rendered.pkl').read_bytes())['eval']
S, keys = kept['samples'], kept['keys']
windows = json.loads((W / 'score/windows.json').read_text())
t = load_trajectory(ROOT / 'data/trajectories' / windows[0]['trajectory'])
robot, limits = robot_of(t), np.asarray(t.joint_limits)
hand = lambda q: robot.hand(np.clip(decode_joints(np.asarray(q, float), limits), limits[:, 0], limits[:, 1])) * 1e3
rng = np.random.default_rng(1)
order = np.argsort(np.roll(rng.permutation(len(S)), 1))
swap = [int(x) for x in np.roll(order, len(S) // 2)]
pile = np.array([(windows[k[1]]['recording'] if k[0] == 'ordinary' else k[1]).split('-')[0] for k in keys])
view = np.array([k[0] for k in keys])
for name, where in (part.split('=') for part in sys.argv[1:]):
    policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
    policy.float().eval()
    plans, wanted = {}, []
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for kind in ('own', 'swap'):
            rows = []
            for low in range(0, len(S), 16):
                if (W / 'rollouts_off').exists():
                    raise SystemExit('asked to stop')
                some = [dict(S[i], **({'images': S[swap[i]]['images']} if kind == 'swap' else {})) for i in range(low, min(low + 16, len(S)))]
                batch = default_collate(some)
                batch['images'] = batch['images'].float().div_(255)
                chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[961000] * len(some), sample_actions=True)
                last = batch['history_action'].numpy()[:, -1] * st['action_std'] + st['action_mean']
                rows.append(decode_actions(chosen.float().cpu().numpy(), last, st)[:, 49])
                if kind == 'own':
                    wanted.append(decode_actions(batch['actions'].numpy()[..., :6], last, st)[:, 49])
            plans[kind] = np.array([hand(q) for q in np.concatenate(rows)])
    aim = np.array([hand(q) for q in np.concatenate(wanted)])
    np.savez(W / 'turn' / f'swap-{name}.npz', aim=aim, **plans)
    for title, m in (('ordinary', view == 'ordinary'), ('near', view == 'eval'), ('several targets', view == 'turneval')):
        own, other = (np.linalg.norm(plans[k] - aim, axis=1)[m] for k in ('own', 'swap'))
        by = defaultdict(list)
        [by[a].append(b) for a, b in zip(pile[m], other - own)]
        piles, draw = list(by), np.random.default_rng(0)
        spread = [np.mean(np.concatenate([by[piles[j]] for j in draw.integers(len(piles), size=len(piles))])) for _ in range(1000)]
        print(time.strftime('%T'), f'{name:8}{title:16}{m.sum():4} states | place after 1.7 s: error with the own picture {own.mean():5.1f} mm, with another pile\'s {other.mean():5.1f}, change {(other - own).mean():+5.1f} '
              f'[{np.percentile(spread, 2.5):+.1f} {np.percentile(spread, 97.5):+.1f}] over {len(piles)} piles | the plan moves by {np.median(np.linalg.norm(plans["swap"] - plans["own"], axis=1)[m]):.0f} mm (median)', flush=True)
    del policy
    torch.mps.empty_cache()
