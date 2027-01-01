"""State of a round with image parts. usage: status3.py [NAME]"""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

W, O = Path(__file__).parent, Path('/Volumes/App Storage/lego-robot-data/outputs') / (sys.argv[1] if len(sys.argv) > 1 else 'entity-sft-corrections-3-A')
s, FIRST = json.loads((O / 'training/sft_training.json').read_text()), 13033
new = [r for r in s['steps'] if r['step'] > FIRST]
print(time.strftime('%T'), '|', s['status'], s.get('stopped_because', ''), '| new steps', len(new))
median = lambda rows, k: round(float(np.median([r[k] for r in rows if k in r])), 3) if any(k in r for r in rows) else None
size = max(25, len(new) // 6)
for a in range(0, len(new), size):
    part = new[a:a + size]
    print(f"  {part[0]['step'] - FIRST:4}-{part[-1]['step'] - FIRST:4}", {k: median(part, k) for k in ('step_seconds', 'data_seconds', 'corrections_wait_seconds', 'action_loss', 'box_loss', 'corrections_action_loss', 'corrections_box_loss', 'gradient_norm')},
          'images', {p: round(float(np.median([r['image_gradient_norm'][p] for r in part])), 3) for p in ('connector', 'encoder')}, 'rate', f"{part[-1]['learning_rate']:.1e}")
moved = [(r['step'] - FIRST, {p: f'{v:.2e}' for p, v in r['image_change'].items()}) for r in new if 'image_change' in r]
if new:
    print('  weights moved, share of their length', moved[:1] + moved[-1:])
    gaps = np.diff([r['completed_at'] for r in new[-60:]])
    print('  between steps, last 60: median', round(float(np.median(gaps)), 2) if len(gaps) else None, 's | MPS GB', round(new[-1]['mps_driver_allocated_bytes'] / 1e9, 1), '| moments', new[-1].get('corrections_moments'))
for v in s['validation']:
    if v['step'] >= FIRST:
        e, m = v['action_error'], v.get('same_state') or {}
        print(f"  SCORE {v['step'] - FIRST:4} | loss {v['score']:.4f} | degrees {e['arm_degrees']:.3f}", {c: round(r['arm_degrees'], 2) for c, r in e['by_command'].items()}, '| separation', m.get('separation'), {k: x['separation'] for k, x in m.items() if isinstance(x, dict) and 'separation' in x})
        for k in ('panel training', 'panel validation'):
            if k in v:
                print('      turning,', k[6:], v[k]['turned'])
rows = [json.loads(line) for line in (W / 'memory-3.jsonl').read_text().splitlines()] if (W / 'memory-3.jsonl').exists() else []
if rows:
    top = max(rows, key=lambda r: r['total'])
    print('  memory GB: now', rows[-1]['total'], 'peak', top['total'], top['each'], '| least available', min(r['available'] for r in rows), '| swap', rows[0]['swap'], '->', rows[-1]['swap'])
print(' ', subprocess.run('memory_pressure | tail -1', shell=True, capture_output=True, text=True).stdout.strip())
