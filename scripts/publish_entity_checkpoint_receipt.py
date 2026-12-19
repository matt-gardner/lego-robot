"""Verify a local trainer-owned checkpoint and atomically publish a lightweight dashboard receipt."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from so101.cloud_checkpoint import atomic_json


def _signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def publish(run):
    path = run / 'training/training_state.pt'
    dst = run / 'checkpoint_receipt.json'
    # Concurrent publishers must not race the monotonicity check or atomic_json's tmp file.
    with (run / '.checkpoint-receipt.lock').open('a+b') as lock, path.open('rb') as f:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ident = _signature(os.fstat(f.fileno()))
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
        f.seek(0)
        state = torch.load(f, map_location='cpu', weights_only=False)
        n = state['step']; model = state['model']; slots = state['optimizer']['state']; log = state['log']
        if type(n) is not int or n <= 0 or not model or state['rng']['backend'] != 'mps':
            raise ValueError('Not a completed MPS training state')
        if not slots or any(v['step'].item() != n for v in slots.values()):
            raise ValueError('Adam slot steps do not match durable step')
        row = log['steps'][-1]
        if row['step'] != n: raise ValueError('Optimizer log does not match durable step')
        receipt = dict(step=n, schema='entity-durable-update-v2', training_state_sha256=digest,
                       training_state_bytes=ident[2], saved_model_tensor_count=len(model), adam_state_count=len(slots))
        binding = log.get('run_config', {}).get('dense_data_identity')
        if binding is not None:
            sample=row['last_live_sample']; delta=row['action_head_max_delta']; h=sample['recording_sha256']
            if not (isinstance(delta,(int,float)) and math.isfinite(delta) and delta>0 and
                    isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h) and
                    isinstance(sample['row'],str) and sample['row'] and type(sample['tick']) is int):
                raise ValueError('Missing or invalid dense sample/update evidence')
            receipt.update(dense_data_identity=binding, trainer_reported_action_head_max_delta=delta,
                           last_live_sample={k:sample[k] for k in ('row','recording_sha256','tick')})
        if _signature(os.fstat(f.fileno())) != ident or _signature(path.stat()) != ident:
            raise RuntimeError('Checkpoint replaced or modified during verification; no receipt published')
        if dst.exists():
            prior=json.loads(dst.read_text())
            if prior['step']>n: raise RuntimeError('Refusing to rewind receipt')
            if prior['step']==n and prior.get('training_state_sha256')==digest: return prior
        atomic_json(dst,receipt)
        print(f'verified step={n}, Adam states={len(slots)}, bytes={ident[2]}, sha256={digest}')
        return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);publish(p.parse_args().run)
