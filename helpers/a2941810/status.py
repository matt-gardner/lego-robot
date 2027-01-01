"""State of the running SFT. usage: status.py [NAME]. The stop rules: from step 750 on no clear rise of the separation, or the SFT error over 1.1 times the start."""
import json, subprocess, sys, time
import numpy as np
from pathlib import Path
O = Path('/Volumes/App Storage/lego-robot-data/outputs') / (sys.argv[1] if len(sys.argv) > 1 else 'entity-sft-corrections-1'); s = json.loads((O / 'training/sft_training.json').read_text()); FIRST = 11363 if len(sys.argv) < 2 else 12363
new = [r for r in s['steps'] if r['step'] > FIRST]; print(time.strftime('%T'), json.loads((O / 'sync_status.json').read_text())['state'], '|', s['status'], '| new steps', len(new))
def med(rows, k): v = [r[k] for r in rows if k in r]; return round(float(np.median(v)), 3) if v else None
if new:
    for a in range(0, len(new), max(25, len(new) // 6)):
        part = new[a:a + max(25, len(new) // 6)]; print(f"  {part[0]['step'] - FIRST:4}-{part[-1]['step'] - FIRST:4}", {k: med(part, k) for k in ('step_seconds', 'data_seconds', 'corrections_wait_seconds', 'action_loss', 'box_loss', 'corrections_action_loss', 'corrections_box_loss', 'gradient_norm')})
    gaps = np.diff([r['completed_at'] for r in new[-60:]]); print('  seconds between steps, last 60: median', round(float(np.median(gaps)), 2) if len(gaps) else None, 'mean', round(float(gaps.mean()), 2) if len(gaps) else None, '| MPS GB', round(new[-1]['mps_driver_allocated_bytes'] / 1e9, 1), '| peak GB', round(max(r.get('peak_memory_bytes', 0) for r in new) / 1e9, 1), '| windows ready', new[-1].get('windows_ready'))
for v in s['validation']:
    if v['step'] < FIRST: continue
    e, m = v['action_error'], v.get('same_state') or {}; print(f"  SCORE {v['step'] - FIRST:4} | SFT loss {v['score']:.4f}", {c: round(r['action_loss'], 4) for c, r in v['by_command'].items()}, '| degrees', round(e['arm_degrees'], 3), {c: round(r['arm_degrees'], 2) for c, r in e['by_command'].items()})
    line = lambda x: f"{x['separation']} err {x['error_mm']} nearest {x['own_target_nearest']:.2f} chance {x['chance']:.2f} n {x['states']}/{x['piles']}" if x.get('own_target_nearest') is not None else f"{x['separation']}"
    if m: print('     all', line(m)); [print('    ', k, line(x)) for k, x in m.items() if isinstance(x, dict) and 'separation' in x]
print(subprocess.run("sysctl -n vm.swapusage; memory_pressure | tail -1", shell=True, capture_output=True, text=True).stdout.strip().replace('\n', ' | '))
