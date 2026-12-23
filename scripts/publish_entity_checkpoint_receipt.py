"""Verify a local trainer-owned checkpoint and atomically publish a lightweight dashboard receipt."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re

import torch
from so101.cloud_checkpoint import atomic_json, fsync_directory, sha256


def _signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _pin_verified(run, path, ident, receipt, prior):
    """The dense producer replaces, never edits, its training_state.pt inode."""
    pins=run/'verified_dense_states';pins.mkdir(exist_ok=True)
    n=receipt['step'];h=receipt['training_state_sha256'];current={'step':n,'sha256':h};fallback=None
    if prior:
        if prior.get('dense_data_identity')!=receipt['dense_data_identity'] or 'retained' not in prior:
            raise ValueError('Cannot rotate a different or unpinned cohort in place')
        fallback=prior['retained']['current' if prior['step']<n else 'fallback']
    if fallback is not None:
        fh=fallback['sha256']
        if not re.fullmatch('[a-f0-9]{64}',fh) or not 0<fallback['step']<n or sha256(pins/(fh+'.pt'))!=fh:
            raise ValueError('Previous verified fallback is missing or damaged')
    blob=pins/(h+'.pt')
    if not blob.exists():
        os.link(path,blob)
        if _signature(blob.stat())!=ident:
            blob.unlink();raise RuntimeError('Producer advanced while pinning checkpoint')
    elif _signature(blob.stat())!=ident and sha256(blob)!=h:
        raise ValueError('Digest-named retained checkpoint does not match contents')
    fsync_directory(pins)
    receipt['retained']={'directory':pins.name,'current':current,'fallback':fallback}
    return pins,{h+'.pt'}|({fallback['sha256']+'.pt'} if fallback else set())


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
        if 'pile_windows' in row:
            count=row['batch_size'];cursor=log['pile_consumed_cursor'];windows=row['pile_windows'];assert cursor==sum(r['batch_size'] for r in log['steps'])==row['samples_seen']==row['next_ordinal'];assert row['ordinal_start']==cursor-count and [w['ordinal'] for w in windows]==list(range(cursor-count,cursor));assert row['image_batch_shape']==[count,1,3,240,320] and row['render_accounting']['samples']==count and row['render_accounting']['label_calls']+row['render_accounting'].get('label_window_hits',0)==51*count
            receipt.update(committed_optimizer_step=n,committed_example_cursor=cursor,consumed_ordinals=[w['ordinal'] for w in windows],physical_batch_size=row['micro_batch_size'],effective_batch_size=count,image_batch_shape=row['image_batch_shape'])
        if log.get('ready_shuffle_contract')=='rolling-native-resident-v1':
            from so101.control_model.rolling_resident import digest as plan_digest
            cp=dict(log['ready_checkpoint_plan']);check=cp.pop('sha256');ws=row['pile_windows'];keys=[x['window_id'] for x in ws];assert plan_digest(cp)==check and cp['step']==n and cp['committed'][-32:]==keys and len(set(keys))==32 and all(w['revision']==cp['pin']['revision'] for w in ws) and set(cp['committed'])<=set(cp['expected']);receipt.update(rolling_revision=cp['pin'],rolling_checkpoint_sha256=check,consumed_recording_ids=sorted({w['recording'] for w in ws}),coverage_round=cp['epoch'],coverage_expected=len(cp['expected']),coverage_committed=len(cp['committed']),atomic_parent_sha256=(log.get('rolling_transitions') or [dict(checkpoint=None)])[-1]['checkpoint'])
        if _signature(os.fstat(f.fileno())) != ident or _signature(path.stat()) != ident:
            raise RuntimeError('Checkpoint replaced or modified during verification; no receipt published')
        prior=json.loads(dst.read_text()) if dst.exists() else None
        if prior and prior['step']>n: raise RuntimeError('Refusing to rewind receipt')
        if prior and prior.get('dense_data_identity')!=binding: raise ValueError('Checkpoint receipt cohort mismatch')
        if binding is not None:
            os.fsync(f.fileno())
            pins,keep=_pin_verified(run,path,ident,receipt,prior)
        atomic_json(dst,receipt)
        if binding is not None:
            # Commit the new pair first. On interruption the prior pair or the
            # new pair is recoverable; a subsequent publication prunes orphans.
            for blob in pins.iterdir():
                if re.fullmatch('[a-f0-9]{64}\\.pt',blob.name) and blob.name not in keep:blob.unlink()
            fsync_directory(pins)
        print(f'verified step={n}, Adam states={len(slots)}, bytes={ident[2]}, sha256={digest}')
        return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);publish(p.parse_args().run)
