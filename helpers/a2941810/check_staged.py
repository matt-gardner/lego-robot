"""The resume of a staged run as far as the data goes, on the CPU, without model or pictures: lineage, sampler plan, window drawing, and that no dropped recording is left. usage: check_staged.py STAGED-NAME [LIST.txt ...]"""
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-mask/src')]
import torch
from so101.control_model.rolling_native_admission import identity, transition
from so101.control_model.rolling_resident import RollingResident, Snapshot, adopt
from so101.sft_view import SftView, current

t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True)
torch.set_num_threads(2)
folder = ROOT / 'outputs' / sys.argv[1]
argv = json.loads((folder / 'prepared.json').read_text())['argv']
value = lambda flag: argv[len(argv) - 1 - argv[::-1].index(flag) + 1]
collection, corrections = Path(value('--collection')), Path(value('--corrections'))
snap = Snapshot(collection.parents[1], revision=collection.name)
assert current(collection.parents[1]) == collection.name
state = torch.load(value('--training-state'), map_location='cpu', mmap=True, weights_only=False)
log = state['log']
now = dict(run_config=dict(copy.deepcopy(log['run_config']), collection=str(collection), dense_data_identity=identity(snap.view), validation_sources=list(snap.view.report['validation_segments'])),
           dataset=dict(log['dataset'], normalization=log['dataset']['normalization']))
transition(state, now, snap.view, value('--training-state'), folder / 'parent-receipt.json')
say('lineage accepted at step', state['step'], '| scores kept', len(json.loads((folder / 'training/validation_history.json').read_text())), '| recording changes', log.get('recording_changes'))
plan = adopt(log['ready_checkpoint_plan'], snap)
queue = RollingResident(snap, plan, capacity=96, produce=lambda s, k: k, lanes=2)
batch = queue.take()
say('ordinary', collection.name[:12], len(snap.data), 'windows; this pass', len(queue.expected), '=', len(queue.expected) // 32, 'steps; first batch', len(batch))
fixes = SftView(corrections / 'revisions' / current(corrections)).report
say('corrections', current(corrections)[:12], len(fixes['recordings']), 'recordings | same scaling', fixes['normalization'] == snap.view.report['normalization'])
out = {line.split()[0].split('/')[-1] for path in sys.argv[2:] for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith('#')}
for name, report in (('ordinary', snap.view.report), ('corrections', fixes)):
    print(name, 'still holds of the', len(out), 'listed:', len(out & {row['trajectory'].split('/')[1] for row in report['recordings'].values()}))
for one in queue.executors:
    one.shutdown()
