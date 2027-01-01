"""Does the model waver between two grasps where it hovers? 16 plans a state, other noise each: how it turns the hand until its own closing. usage: waver.py WEIGHTS"""
import pickle, sys
import numpy as np
import byheart as b
import torch
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints
rows = [r for f in sorted(b.W.glob('byheart-panel*.pkl')) for r in pickle.loads(f.read_bytes())]
rng = np.random.default_rng(2)
chosen = [r for r in rows if r['kind'] == 'new'] + [rows[i] for g in ('apart', 'guard') for i in rng.permutation([i for i, r in enumerate(rows) if r['kind'] == g and np.linalg.norm(b.change(r['planner'], b.closes(r['planner']))[3:]) >= (10 if g == 'apart' else 0)])[:24]]
loaded = load_entity_checkpoint(b.ROOT / 'outputs' / sys.argv[1], 'mps'); loaded[0].float().eval()
s, policy, out = loaded[2], BatchPolicy(loaded, sizes=(16,)), {}
for r in chosen:
    with torch.no_grad():
        chunks = policy.decide([dict(r['sample'])] * 16, list(range(100, 116)))[0]
    last = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
    plans = [decode_joints(decode_actions(np.asarray(c, np.float32), last, s), r['limits']) for c in chunks]
    own = np.array([b.change(p, b.closes(p)) for p in plans]); need = b.change(r['planner'], b.closes(r['planner']))
    axis = int(np.abs(need[3:]).argmax()) + 3
    out.setdefault(r['kind'], []).append((need[axis], np.sort(own[:, axis]), np.linalg.norm(need[:3]), np.linalg.norm(own[:, :3] - own[:, :3].mean(0), axis=1).mean(), np.linalg.norm(own[:, :3].mean(0) - need[:3])))
    if r['kind'] == 'new':
        print(r['id'][:14], 'needs', round(need[axis]), 'deg, the 16 plans turn', own[:, axis].round().astype(int)[np.argsort(own[:, axis])].tolist(), '| shift needed mm', need[:3].round().astype(int).tolist(), 'planned mean', own[:, :3].mean(0).round().astype(int).tolist())
for g, own in out.items():
    print(g, len(own), '| spread of the 16 turns, deg, median', round(float(np.median([o[1].std() for o in own])), 1), '| both ways (3 or more plans over 5 deg each way)', sum((o[1] > 5).sum() >= 3 and (o[1] < -5).sum() >= 3 for o in own), '| nearest of the 16 to the need, deg, median', round(float(np.median([np.abs(o[1] - o[0]).min() for o in own])), 1), '| mean of the 16 off by', round(float(np.median([abs(o[1].mean() - o[0]) for o in own])), 1), '| shift: spread mm', round(float(np.median([o[3] for o in own])), 1), 'mean off mm', round(float(np.median([o[4] for o in own])), 1), 'of', round(float(np.median([o[2] for o in own])), 1))
