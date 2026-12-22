"""Render one real 32-window training batch from the current SFT view. No model or optimizer.

usage: check_sft_batch.py DATA REPORT.json

Uses the production sampler, four worker processes, graph reuse, simulated
command boxes and the dataset's own tensor assembly. Needs the Metal renderer.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from so101.control_model.rolling_native_loader import NativeRolling
from so101.control_model.rolling_resident import RollingResident, Snapshot
from so101.control_model.simulation_dataset import EntityTrajectoryDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    os.environ.setdefault('SO101_LDRAW_SOURCE', str(args.data / 'catalog/source'))
    snapshot = Snapshot(args.data / 'sft')
    report = snapshot.view.report

    def dataset(root):
        return EntityTrajectoryDataset(root, 50, 4, normalization=report['normalization'],
                                       excluded_sources=tuple(report['validation_segments']), wrist_rgb_provider=object(), current_rgb_only=True)

    sampler = RollingResident(snapshot)
    plan = sampler.checkpoint()
    sampler.close()
    loader = NativeRolling(snapshot, dataset(snapshot.root), dict(pile_consumed_cursor=0, ready_checkpoint_plan=plan, steps=[dict(step=0)]), dataset)
    try:
        begin = time.monotonic()
        batch, _, accounting, stats, packets, lasts = loader.get_batch(32)
        loader.committed(32)
        seconds = time.monotonic() - begin
    finally:
        loader.close()
    assert np.isfinite(batch['actions'].numpy()).all() and batch['images'].std() > 0 and batch['entity_visibility'].any()
    assert accounting['samples'] == accounting['rgb_frames'] == 32 and accounting['fallback_frames'] == 0
    digests = {key: hashlib.sha256(value.numpy().tobytes()).hexdigest() for key, value in sorted(batch.items()) if hasattr(value, 'numpy')}
    result = dict(result='PASS', revision=snapshot.revision, windows=len(snapshot.data), seconds=seconds,
                  commands=dict(Counter(p['sparse_task'] for p in packets)), piles=len({p['pile_id'] for p in packets}),
                  workers=len({p['telemetry']['pid'] for p in packets}), bindings=dict(Counter(p['telemetry']['binding'] for p in packets)),
                  accounting={k: v for k, v in accounting.items() if k != 'recording_ids'}, tensors=digests,
                  images={p['window_id']: last['images'][0]['sha256'] for p, last in zip(packets, lasts)})
    args.report.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('tensors', 'images')}))


if __name__ == '__main__':
    main()
