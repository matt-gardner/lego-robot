"""Every 20 s: finished attempts to attempts-3, their files first, then their line. Prints when COUNT are there, or when the player is gone, and ends. usage: deliver.py COUNT"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
F = Path(__file__).parent/(sys.argv[2] if len(sys.argv) > 2 else 'rollouts-2'); O = Path(__import__('os').environ['LEGO_PLANNER'])/(sys.argv[3] if len(sys.argv) > 3 else 'attempts-3'); want = int(sys.argv[1])
for k in ('decisions', 'motion'): (O/k).mkdir(parents=True, exist_ok=True)
def put(a, b): part = b.with_name('.' + b.name); shutil.copyfile(a, part); part.chmod(0o644); part.replace(b)
put(F/'starts.json', O/'starts.json'); gone = 0
while True:
    text = (F/'attempts.jsonl').read_text() if (F/'attempts.jsonl').exists() else ''; rows = [json.loads(l) for l in text[:text.rfind('\n') + 1].splitlines()]
    for r in rows:
        for k in ('decisions', 'motion'):
            a, b = F/k/f"{r['attempt']}.npz", O/k/f"{r['attempt']}.npz"
            if a.exists() and not b.exists(): put(a, b)
    have = [r for r in rows if all((O/k/f"{r['attempt']}.npz").exists() for k in ('decisions', 'motion'))]; part = O/'.attempts.jsonl'; part.write_text(''.join(json.dumps(r) + '\n' for r in have)); part.chmod(0o644); part.replace(O/'attempts.jsonl')
    gone = gone + 1 if subprocess.run(['pgrep', '-f', 'rollouts.py play'], capture_output=True).returncode else 0
    if len(have) >= want or gone > 15: break
    time.sleep(20)
print(time.strftime('%T'), len(have), 'delivered', '(the player is gone)' if gone else '')
for c in ('grasp', 'view', 'place', 'push'): print(c, {k: f"{sum(x['success'] for x in p)}/{len(p)}" for k in ('whole', 'late', 'late beside') if (p := [x for x in have if x['command'] == c and x['kind'] == k])})
