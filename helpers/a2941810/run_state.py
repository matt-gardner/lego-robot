"""What a run said so far: scores of every scoring (own weights and average) and the steps' losses. usage: run_state.py RUN [START-STEP]"""
import json, os, sys, numpy as np
T = os.environ['LEGO_ROOT'] + f'/outputs/{sys.argv[1]}/training/'; first = int(sys.argv[2]) if len(sys.argv) > 2 else 13483
l = json.load(open(T + 'sft_training.json')); print(l.get('status'), l.get('stopped_because'), 'step', l['steps'][-1]['step'])
def show(n, h):
    a = h['action_error']; p = {k[6:]: (v['steady']['spread_deg'] if 'steady' in v else v['separation']) for k, v in h.items() if k.startswith('panel ')}
    print(f"{n:8} {h['step']} all {a['arm_degrees']:.2f}", {k: round(x['arm_degrees'], 2) for k, x in a['by_command'].items()}, 'grasps by view', h.get('grasps_by_view'), 'box', round(h['components']['box_loss'], 4), 'depth', round(h['components']['depth_loss'], 5), 'vis', round(h['components']['visibility_loss'], 3), p)
try:
    for h in json.load(open(T + 'validation_history.json')):
        if h['step'] >= first: show('own', h)
except FileNotFoundError: pass
for h in l.get('validation_of_average', []):
    if h['step'] >= first: show('average', h)
s = [r for r in l['steps'] if r['step'] > first]
if s:
    print('seconds per step', np.round(np.percentile([r['step_seconds'] for r in s], [10, 50, 90, 100]), 2).tolist())
    keys = [k for k, v in s[-1].items() if isinstance(v, float) and ('loss' in k or 'gradient' in k or k in ('mask_to_base', 'learning_rate'))]
    size = max(1, min(50, len(s) // 4)) if len(s) < 200 else 50
    for i in range(0, len(s), size): print(f"  {s[i]['step'] - first}-{s[min(i + size, len(s)) - 1]['step'] - first}", {k: float(f"{np.mean([r[k] for r in s[i:i + size] if k in r]):.3g}") for k in keys})
