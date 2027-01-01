"""Makes a finished local run a parent that can be staged from: checks its last state and writes checkpoint_receipt.json and verified_dense_states as the older runs have them. usage: receipt_of.py FOLDER"""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

run = Path(os.environ['LEGO_ROOT']) / 'outputs' / sys.argv[1]
assert not (run / 'checkpoint_receipt.json').exists(), 'it has one'
with open(run / 'training/training_state.pt', 'rb') as f:
    here = hashlib.file_digest(f, 'sha256').hexdigest()
state = torch.load(run / 'training/training_state.pt', map_location='cpu', weights_only=False, mmap=True)
log, moments, n = state['log'], state['optimizer']['state'], state['step']
assert n == log['steps'][-1]['step'] and log['status'] in ('stopped', 'completed') and all(int(v['step']) == n for v in moments.values()) and len(moments) == len(state['model'])
assert log['pile_consumed_cursor'] == sum(x['batch_size'] for x in log['steps'])
assert all(torch.isfinite(v).all() for part in (state['model'], state.get('mask_head', {}).get('model', {}), state.get('image_parts', {}).get('model', {})) for v in part.values()), 'not finite'
weights = torch.load(run / 'training/model.pt', map_location='cpu', weights_only=True, mmap=True)
assert all(torch.equal(weights[k].float(), v.float()) for part in (state['model'], state.get('image_parts', {}).get('model', {})) for k, v in part.items()), 'model.pt is not this state'
parent = json.loads((run / 'parent-receipt.json').read_text())
assert log['run_config']['dense_data_identity'] == parent['dense_data_identity']
blob = run / 'verified_dense_states' / f'{here}.pt'
blob.parent.mkdir(exist_ok=True)
os.link(run / 'training/training_state.pt', blob)
receipt = dict(step=n, schema=parent['schema'], training_state_sha256=here, training_state_bytes=blob.stat().st_size, saved_model_tensor_count=len(state['model']), adam_state_count=len(moments),
               dense_data_identity=parent['dense_data_identity'], committed_optimizer_step=n, committed_example_cursor=log['pile_consumed_cursor'], model_parts=log.get('model_parts'),
               retained=dict(current=dict(sha256=here, step=n)), changed_from=parent['training_state_sha256'])
(run / 'checkpoint_receipt.json').write_text(json.dumps(receipt, indent=2))
print('receipt for step', n, here[:12], '| mask head after', state.get('mask_head', {}).get('taken'), 'steps, image parts after', state.get('image_parts', {}).get('taken'), '| start scores', [m['step'] for m in log['validation'] if m['step'] == n])
(run / 'end_scores.json').write_text(json.dumps([m for m in log['validation'] if m['step'] == n][-1]))
