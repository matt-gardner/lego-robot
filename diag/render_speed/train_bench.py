"""Short training runs from the base model with live rendering. Saves no checkpoint; prints JSON lines.

usage: train_bench.py DATA [--workers N] [--samples N] [--steps N] [--seconds N] [--reuse-batch]

``--reuse-batch`` trains on one rendered batch with the workers stopped: the model's own speed.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import psutil
import torch

from so101.control_model.modeling_entity_smolvla import EntityModelConfig, attach_entity_modules, load_smolvla
from so101.control_model.rolling_native_loader import TASKS, NativeRolling
from so101.control_model.rolling_resident import RollingResident, Snapshot
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.train_entity_sim import supervised_batch_losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--seconds', type=float, default=240)
    parser.add_argument('--reuse-batch', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(61000)
    np.random.seed(61000)
    config = EntityModelConfig(history_steps=4, depth_input=False, current_rgb_only=True)
    policy = load_smolvla(next((Path(os.environ['HF_HOME']) / 'hub/models--lerobot--smolvla_base/snapshots').iterdir()))
    attach_entity_modules(policy, config)
    policy = policy.to('mps').train()
    policy.model.vlm_with_expert.lm_expert.float()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=1e-10)
    snapshot = Snapshot(args.data / 'sft')
    report = snapshot.view.report

    def dataset(root):
        return EntityTrajectoryDataset(root, 50, 4, config.max_entities, normalization=report['normalization'],
                                       excluded_sources=tuple(report['validation_segments']), wrist_rgb_provider=object(), current_rgb_only=True)

    sampler = RollingResident(snapshot)
    plan = sampler.checkpoint()
    sampler.close()
    began = time.monotonic()
    loader = NativeRolling(snapshot, dataset(snapshot.root), dict(pile_consumed_cursor=0, ready_checkpoint_plan=plan, steps=[dict(step=0)]), dataset,
                           workers=args.workers, renderer=dict(samples=args.samples))
    rows, batch, stopped = [], None, False
    try:
        for step in range(1, args.steps + 1):
            start = time.monotonic()
            if start - began > args.seconds:
                break
            packets = []
            if batch is None or not args.reuse_batch:
                batch, _, _, stats, packets, _ = loader.get_batch(32)
            elif not stopped:
                loader.close()
                stopped = True
                start = time.monotonic()
            data = time.monotonic()
            losses, *_ = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., 1., micro_batch_size=32)
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
            optimizer.step()
            torch.mps.synchronize()
            end = time.monotonic()
            if packets:
                loader.committed(32)
            mix = Counter(p['sparse_task'] for p in packets)
            rows.append(dict(step=step, total=end - start, data=data - start, model=end - data, at=end - began, loss=float(losses['loss']), norm=norm,
                             ready=stats['windows_ready'], mix=[mix[t] for t in TASKS], piles=len({p['pile_id'] for p in packets}),
                             render=float(np.mean([p['telemetry']['end'] - p['telemetry']['begin'] for p in packets])) if packets else 0))
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}), flush=True)
        workers = loader.pool.watch.data
        available = psutil.virtual_memory().available
    finally:
        if not stopped:
            loader.close()
    late = rows[len(rows) // 3:]
    mean = lambda k: round(float(np.mean([r[k] for r in late])), 3)
    print(json.dumps(dict(summary=True, workers=args.workers, samples=args.samples, reuse=args.reuse_batch, steps=len(rows), measured_steps=len(late),
                          first_batch_seconds=round(rows[0]['data'], 1), step=mean('total'), data=mean('data'), data_median=round(float(np.median([r['data'] for r in late])), 3),
                          data_max=round(max(r['data'] for r in late), 3), model=mean('model'), windows_per_second=round(32 * (len(late) - 1) / (late[-1]['at'] - late[0]['at']), 2),
                          mix=np.mean([r['mix'] for r in rows], 0).round(2).tolist(), mix_min=np.min([r['mix'] for r in rows], 0).tolist(),
                          mix_max=np.max([r['mix'] for r in rows], 0).tolist(), peak_all_gib=round(workers['peak_with_parent_bytes'] / 2**30, 1),
                          peak_workers_gib=round(workers['peak_workers_bytes'] / 2**30, 1), min_available_gib=round(workers['min_available_bytes'] / 2**30, 1))))


if __name__ == '__main__':
    main()
