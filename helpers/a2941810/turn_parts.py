"""Where does the turning of the panel sink? The same questions as Mix.panel ('middle'), by the size of the turn needed, its direction and the size of the pile. usage: turn_parts.py NAME=WEIGHTS ..."""
import hashlib
import json
import sys

import numpy as np
import torch

import quick
from rl_mix import ROOT, Mix, decode_actions, decode_joints
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy

found = {}
for name, weights in (word.split('=') for word in sys.argv[1:]):
    loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    mix, decide, s = Mix(loaded[2], 1), BatchPolicy(loaded, sizes=(16,)).decide, loaded[2]
    rows, plans = mix.asked['middle'], []
    with torch.no_grad():
        for low in range(0, len(rows), 16):
            some = rows[low:low + 16]
            samples = [dict(r['sample'], images=np.array(mix.pictures[r['number']]), actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool), entity_camera_position=np.zeros((4, 3), np.float32), task='grasp') for r in some]
            draws = []
            for d in range(2):
                chunks = decide(samples, [int(hashlib.sha256(f"{r['id']}/{r.get('tick', r['first'])}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
                draws.append([decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32), s), r['limits']) for r, c in zip(some, chunks)])
            plans += list(zip(*draws))
    orders = np.array([r['applied'] for r in rows])
    found[name] = np.degrees(np.array(plans)[:, :, -1, 4] - orders[:, None, 4]).mean(1)
    del loaded
    torch.mps.empty_cache()
theirs = np.degrees([r['wanted'][-1, 4] - r['applied'][4] for r in rows])
near = np.array([bool(r['middling']) for r in rows])
seen = np.array([float(np.asarray(r['sample']['entity_box'])[:, 7].any()) for r in rows])
share = lambda x, k: float(np.dot(x[k], theirs[k]) / np.dot(theirs[k], theirs[k])) if k.any() else float('nan')
parts = {'all': near, 'needs 5-10 degrees': near & (abs(theirs) < 10), 'needs 10-15': near & (abs(theirs) >= 10) & (abs(theirs) < 15), 'needs 15 and more': near & (abs(theirs) >= 15), 'to the left (+)': near & (theirs > 0), 'to the right (-)': near & (theirs < 0)}
first = next(iter(found))
rng = np.random.default_rng(0)
piles = np.array([r['pile'] for r in rows])
for part, k in parts.items():
    print(f"{part:22} {int(k.sum()):4}", ' | '.join(f"{name} share {share(x, k):.3f}, right way {np.mean(x[k] * theirs[k] > 0):.2f}, under 2 degrees {np.mean(abs(x[k]) < 2):.2f}" for name, x in found.items()))
for name, x in found.items():
    if name == first:
        continue
    names, change = np.unique(piles[near]), []
    for _ in range(2000):
        drawn = np.concatenate([np.flatnonzero(near & (piles == p)) for p in rng.choice(names, len(names))])
        change.append(share(x, drawn) - share(found[first], drawn))
    print(f"{name} against {first}: change of the share {share(x, near) - share(found[first], near):+.3f}, 95% range over {len(names)} piles {np.percentile(change, 2.5):+.3f} to {np.percentile(change, 97.5):+.3f}")
