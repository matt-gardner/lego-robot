"""Writes the receipt of the staged continuation from the state it really continues, after checking that state. No step may have been taken."""
import hashlib
import json
import os
from pathlib import Path

import torch

O = Path(os.environ['LEGO_ROOT']) / 'outputs'
old, new = O / 'test-150-B-weaker-pull', O / 'entity-sft-corrections-4-weaker-pull'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


here = sha(new / 'training/training_state.pt')
assert here == sha(old / 'training/training_state.pt'), 'not the state that test B saved'
for name in ('model.pt', 'averaged/model.pt', 'sft_training.json'):
    assert sha(new / 'training' / name) == sha(old / 'training' / name), name
state = torch.load(new / 'training/training_state.pt', map_location='cpu', weights_only=False, mmap=True)
log, moments = state['log'], state['optimizer']['state']
assert state['step'] == log['steps'][-1]['step'] == 13183 and all(int(v['step']) == 13183 for v in moments.values())
assert log['pile_consumed_cursor'] == sum(x['batch_size'] for x in log['steps'])
first = json.loads((old / 'parent-receipt.json').read_text())
assert log['run_config']['dense_data_identity'] == first['dense_data_identity']
receipt = dict(step=13183, schema=first['schema'], training_state_sha256=here, training_state_bytes=(new / 'training/training_state.pt').stat().st_size,
               adam_state_count=len(moments), dense_data_identity=first['dense_data_identity'], committed_optimizer_step=13183, committed_example_cursor=log['pile_consumed_cursor'],
               model_parts=log.get('model_parts'), changed_from=first['training_state_sha256'], continues=str(old), first=first)
(new / 'parent-receipt.json').write_text(json.dumps(receipt, indent=2))
print('receipt written', here[:12], 'cursor', receipt['committed_example_cursor'], 'average in the state:', bool(state.get('average')))
for name in ('dashboard_sync.lock', 'local_process.json', 'remote_status.json', 'sync_status.json', 'sft_training.json'):
    (new / name).unlink(missing_ok=True)
(new / 'trainer.log').rename(new / 'trainer-first-start.log')
