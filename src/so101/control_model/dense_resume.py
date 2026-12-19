"""Bind exact optimizer continuation to the staged dense cohort, split and train-only scaler."""
from pathlib import Path
import math
from so101.control_model.dense_tape import read, sha


def versioned_dense_inputs(collection: Path, validation_split: Path, qualification: Path):
    report=read(collection/'collection.json'); receipt_path=collection/'staging-receipt.json'
    if 'decision_sha256' not in report and not receipt_path.exists():
        return None, None  # historical format; no new-cohort continuation implied
    if not receipt_path.is_file():raise ValueError('Versioned dense cohort missing staging receipt')
    receipt=read(receipt_path);scaler=collection/'normalization.json'
    identity={k:sha(p) for k,p in [('collection_sha256',collection/'collection.json'),('split_sha256',validation_split),('normalization_sha256',scaler)]}
    if any(receipt.get(k)!=v for k,v in identity.items()) or receipt.get('validation_rows_used_in_fit')!=0:
        raise ValueError('Dense cohort, split or train-only normalization differs from staging receipt')
    values=read(scaler); names={'action_mean','action_std','state_mean','state_std'}
    if set(values)!=names or any(not isinstance(v,list) or len(v)!=6 or any(type(x) not in (float,int) or not math.isfinite(x) or (k.endswith('_std') and x<=0) for x in v) for k,v in values.items()):
        raise ValueError('Invalid dense six-joint training normalization')
    identity.update(qualification_sha256=sha(qualification),staging_receipt_sha256=sha(receipt_path));return identity,values


def check_dense_resume(identity, normalization, state, model_resume):
    prior=(state or {}).get('log',{}); old=prior.get('run_config',{}).get('dense_data_identity')
    if identity is None and old is None:return
    if identity is None or model_resume is not None:
        raise ValueError('Versioned dense runs require a pinned fresh base or an exact training-state continuation, not a model/scaler import')
    if state is not None and (identity!=old or normalization!=prior.get('dataset',{}).get('normalization')):
        raise ValueError('Dense optimizer/scaler continuation rejected: data binding missing or incompatible; start a fresh phase')
