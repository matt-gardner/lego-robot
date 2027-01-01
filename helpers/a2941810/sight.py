"""Plans for 21f1f7ff's sight_score.py: is a plan's end off along the camera's line of sight or across it? The remade evaluation set of grasps, never for training. Built on mirror.py.
usage: sight.py render | score OUT-FOLDER NAME=WEIGHTS...      One file per weights: ids, plan_rad (answers, 16 draws, 50 steps, 6) in absolute joint angles."""
import hashlib
from pathlib import Path
import pickle
import sys
import threading

import mirror
import numpy as np

import os
REST = os.environ.get('SIGHT_SET') == 'rest'  # The way from rest, for rest_score.py, in the same form.
mirror.SET = mirror.SET.with_name('EVALUATION-ONLY-grasp-from-rest-20261226' if REST else 'EVALUATION-ONLY-grasp-same-state-remade-final-20261225')
mirror.KEPT = mirror.W / ('panels/rest.pkl' if REST else 'panels/sight.pkl')
ROOT, B, DRAWS, say = mirror.ROOT, mirror.B, mirror.DRAWS, mirror.say


def score(out, weights):
    import torch
    from torch.utils.data import default_collate

    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
    from so101.trajectory_data import decode_actions, decode_joints

    threading.Thread(target=mirror.watch, daemon=True).start()
    torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
    rows = pickle.loads(mirror.KEPT.read_bytes())['rows']
    seed = lambda row, draw: int(hashlib.sha256(f"{row['id']}/{draw}".encode()).hexdigest()[:7], 16)
    out.mkdir(parents=True, exist_ok=True)
    for name, where in weights:
        to = out / f'{name}.npz'
        if to.exists():
            continue
        policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.eval()
        jobs, plans = [(i, d) for i in range(len(rows)) for d in range(DRAWS)], None
        with isolated_evaluation(policy, 'mps'), torch.no_grad():
            for low in range(0, len(jobs), B):
                some = jobs[low:low + B]
                part = default_collate([rows[i]['sample'] for i, _ in some])
                part['images'] = part['images'].float().div_(255)
                chunks = supervised_batch_losses(policy, part, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=B, window_seeds=[seed(rows[i], d) for i, d in some], sample_actions=True).float().cpu().numpy()
                if plans is None:
                    plans = np.zeros((len(rows), DRAWS, *chunks.shape[1:2], 6), np.float32)
                for (i, d), chunk in zip(some, chunks, strict=True):
                    limits = rows[i]['limits']
                    last = (np.asarray(rows[i]['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])).astype(np.float32)
                    plans[i, d] = np.clip(decode_joints(decode_actions(chunk[..., :6], last, st), limits), limits[:, 0], limits[:, 1])
                if low // B % 200 == 0:
                    say(name, low, 'of', len(jobs))
        part = to.with_suffix('.part.npz')
        np.savez(part, ids=np.array([r['id'] for r in rows]), plan_rad=plans)
        part.replace(to)
        say(name, 'done')
        del policy
        torch.mps.empty_cache()


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        mirror.render(ROOT / 'data/corrections' / ('plans-rest' if REST else 'plans-sight'))
    else:
        score(Path(sys.argv[2]), [a.split('=') for a in sys.argv[3:]])
