"""The plans of weights at the decisions of a set, as absolute joint targets in radians, for push_parting_score.py. usage: plans_for.py SET WEIGHTS OUT.npz [--training]
SET is a folder with trajectories/. All answers of a state get the same noise; the mean of 4 samples is kept, and each sample. One renderer, then one set of weights. Nothing is trained."""
import argparse
import hashlib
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

from so101.control_model.modeling_entity_smolvla import EntityModelConfig, load_entity_checkpoint
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.corrections import EVALUATION, CorrectionBatches, open_main, publish_corrections
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions, decode_joints

parser = argparse.ArgumentParser()
parser.add_argument('set', type=Path), parser.add_argument('weights'), parser.add_argument('out', type=Path), parser.add_argument('--training', action='store_true')
args = parser.parse_args()
W, ROOT, B, DRAWS, say = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 8, 4, lambda *a: print(time.strftime('%T'), *a, flush=True)
name = args.set.name
kept = W / 'panels' / f'plans-{name}.pkl'
if not kept.exists():
    base = ROOT / 'outputs/entity-sft-corrections-2-same-model/training'
    config = EntityModelConfig(**json.loads((base / 'entity_config.json').read_text()))
    norm = json.loads((base / 'metadata.json').read_text())['normalization']
    own = ROOT / 'data/corrections' / f'plans-{name}'
    for folder in sorted(args.set.resolve().glob('trajectories/pile_*/traj_*')):
        link = own / 'trajectories' / folder.parent.name / folder.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(folder.resolve())
    view, skipped = publish_corrections(own, open_main(ROOT / 'data'), evaluation=not args.training)
    say(len(view.report['corrections']), 'answers accepted, left out', skipped)
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    batches = CorrectionBatches(own / 'sft', make, seed=0, workers=1, renderer={'samples': 256}, use=None if args.training else EVALUATION)
    try:
        entries, rows, keys = batches.snapshot.view.report['corrections'], [], []
        for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
            rid = batches.snapshot.segments[segment][0]['recording_id']
            if int(key.rsplit(':', 1)[1]) == entries[rid]['decision_frame']:
                where = batches.snapshot.view.report['recordings'][rid]['trajectory']
                keys.append(key)
                rows.append(dict(id=where.split('/')[1], pile=where.split('/')[0], state=str(entries[rid].get('same_state') or rid), limits=np.asarray(batches.snapshot.view.trajectory(where).joint_limits)))
        for row, packet in zip(rows, batches.packets(keys), strict=True):
            row['sample'] = packet['sample']
    finally:
        batches.close()
    kept.write_bytes(pickle.dumps(rows))
    say(len(rows), 'rendered')
if args.weights == 'render-only':
    raise SystemExit
rows = pickle.loads(kept.read_bytes())
torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
policy, _, st = load_entity_checkpoint(ROOT / 'outputs' / args.weights, 'mps')
config = _
policy.float().eval()
seed = lambda row, draw: int(hashlib.sha256(f"{row['pile']}/{row['state']}/{draw}".encode()).hexdigest()[:7], 16)
draws = []
with isolated_evaluation(policy, 'mps'), torch.no_grad():
    for draw in range(DRAWS):
        plans = []
        for low in range(0, len(rows), B):
            if (W / 'rollouts_off').exists():
                raise SystemExit('asked to stop')
            some = rows[low:low + B]
            batch = default_collate([r['sample'] for r in some])
            batch['images'] = batch['images'].float().div_(255)
            chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=B, window_seeds=[seed(r, draw) for r in some], sample_actions=True).float().cpu().numpy()
            for chunk, row in zip(chosen, some, strict=True):
                last = np.asarray(row['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
                plans.append(np.clip(decode_joints(decode_actions(chunk, last.astype(np.float32), st), row['limits']), row['limits'][:, 0], row['limits'][:, 1]))
        draws.append(np.array(plans))
np.savez_compressed(args.out, ids=np.array([r['id'] for r in rows]), plan_rad=np.mean(draws, 0), samples_rad=np.array(draws), piles=np.array([r['pile'] for r in rows]), states=np.array([r['state'] for r in rows]),
                    weights=args.weights, note='mean of 4 samples; all answers of a state get the same noise in each')
say('written', args.out, np.mean(draws, 0).shape)
