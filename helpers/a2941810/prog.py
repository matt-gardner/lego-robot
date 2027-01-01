"""Progress of a run. usage: prog.py NAME FIRST-STEP"""
import json
import statistics as st
import sys
import time

O = f'/Volumes/App Storage/lego-robot-data/outputs/{sys.argv[1]}/training/'
W = '/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/'
d = json.load(open(O + 'sft_training.json'))
rows = [r for r in d['steps'] if r['step'] > int(sys.argv[2])]
print(d.get('status'), len(rows), 'steps in the log, last', rows[-1]['step'], time.strftime('%T'))
KEYS = 'action_loss box_loss depth_loss mask_loss corrections_loss corrections_action_loss corrections_mask_loss gradient_norm mask_gradient_norm mask_to_base image_gradient_norm image_change learning_rate'.split()
pick = lambda r, k: round(r[k], 7 if k == 'learning_rate' else 3) if isinstance(r.get(k), (int, float)) else None
for r in rows[:3] + rows[-4:]:
    print(r['step'], round(r['step_seconds'], 2), 's', {k: pick(r, k) for k in KEYS if pick(r, k) is not None}, 'GPU', round(r['mps_driver_allocated_bytes'] / 1e9, 1), 'GB, waits', round(r.get('corrections_wait_seconds', 0), 2))
if len(rows) > 5:
    s = [r['step_seconds'] for r in rows[3:]]
    print('seconds per step: middle', round(st.median(s), 2), 'mean', round(st.mean(s), 2), 'most', round(max(s), 1), '| last 50 mean', round(st.mean(s[-50:]), 2))
    for a, b in ((0, 50), (50, 100), (100, 200), (200, 500), (500, 1000), (1000, 1500), (1500, 2000)):
        part = rows[a:b]
        if len(part) > 5:
            print(f'  steps {a}-{a + len(part)}:', {k: round(st.mean(r[k] for r in part if isinstance(r.get(k), (int, float))), 3) for k in KEYS[:10] if isinstance(part[0].get(k), (int, float))})
m = [json.loads(x) for x in open(W + f'memory-{sys.argv[1]}.jsonl')]
print('memory now', m[-1]['total'], m[-1]['each'], '| peak', max(x['total'] for x in m), '| free', m[-1]['available'], 'least free', min(x['available'] for x in m), '| swap', m[0]['swap'], '->', m[-1]['swap'])
v = json.load(open(O + 'validation_history.json'))
print('scored at', [h['step'] for h in v][-4:])
