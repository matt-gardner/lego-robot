"""Speed, waiting, validation, memory and loss over a trainer run. usage: OUTPUT_FOLDER"""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
log = json.loads((root / 'sft_training.json').read_text())
steps = log['steps']
detail = [json.loads(x) for x in (root / 'windows.jsonl').open()]
memory = {d['step']: d['pile_producer']['telemetry']['memory'] for d in detail}
wall = np.diff([s['completed_at'] for s in steps])
validations = {v['step']: v for v in log['validation']}
print('status', log['status'], 'steps', len(steps), 'render', {k: log['dense_live'][k] for k in ('render_workers', 'render_samples')})
print('steps      | step s | data s | wall s per step incl. saves and validation | loss action box | mps GiB | peak all GiB | available min GiB')
for a in range(0, len(steps), 25):
    part = steps[a:a + 25]
    mean = lambda k: np.mean([s[k] for s in part])
    m = memory[part[-1]['step']]
    print(f"{part[0]['step']:4}-{part[-1]['step']:4} | {mean('step_seconds'):.2f} | {mean('data_seconds'):.3f} | {wall[max(a - 1, 0):a + 24].mean():.2f} | {mean('loss'):.3f} {mean('action_loss'):.3f} {mean('box_loss'):.3f}"
          f" | {part[-1]['mps_driver_allocated_bytes'] / 2**30:.1f} | {m['peak_with_parent_bytes'] / 2**30:.1f} | {m['min_available_bytes'] / 2**30:.1f}")
kinds = {}
for v in log['validation']:
    kinds.setdefault(v['kind'], []).append(v['validation_wall_s'])
print('validation seconds', {k: (len(v), round(float(np.mean(v)), 2)) for k, v in kinds.items()}, 'poses', log['validation'][-1]['n_poses'])
print('validation loss', [(s, round(validations[s]['mean_loss'], 3), round(validations[s]['components']['action_loss'], 3)) for s in sorted(validations)][::6], 'last', round(log['validation'][-1]['mean_loss'], 3))
print('saves', [(s['step'], round(s['checkpoint_save_seconds'], 2)) for s in steps if 'checkpoint_save_seconds' in s])
data = np.array([s['data_seconds'] for s in steps[5:]])
print('data wait after step 5: mean', data.mean().round(3), 'median', np.median(data).round(3), 'p95', np.percentile(data, 95).round(2), 'max', data.max().round(2), 'steps waiting over 0.5 s', int((data > .5).sum()))
mix = np.array([[s['batch_command_counts'][t] for t in ('view', 'grasp', 'place', 'push')] for s in steps])
print('mix mean/min/max', mix.mean(0).round(2), mix.min(0), mix.max(0), 'log bytes', (root / 'sft_training.json').stat().st_size)
print('whole run seconds', round(steps[-1]['completed_at'] - steps[0]['completed_at']), 'for', len(steps) - 1, 'steps')
