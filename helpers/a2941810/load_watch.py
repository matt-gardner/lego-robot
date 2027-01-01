"""Read-only: decisions and episodes per interval of a running comparison, with memory. usage: load_watch.py SERVER_FOLDER SECONDS. Appends to load_watch.jsonl next to this file."""
import json, re, subprocess, sys, time
from pathlib import Path
F, S, OUT = Path(sys.argv[1]), float(sys.argv[2]), Path(__file__).with_name('load_watch.jsonl')
last, began, mark = {}, time.time(), time.time(); before = None
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
while time.time() - began < S:
    for p in F.glob('*.npz'):
        if m := re.fullmatch(r'(?:act|seen)-(\d+)-(\d+)', p.stem): last[m[1]] = max(last.get(m[1], 0), int(m[2]))
    if time.time() - mark >= 10:
        now = (sum(last.values()), sum(sum(1 for _ in f.open()) for f in F.glob('episodes-*.jsonl')), len(last))
        if before and before[2] == now[2]:
            row = dict(t=time.strftime('%T'), decisions_min=round(60 * (now[0] - before[0]) / (time.time() - mark)), episodes=now[1] - before[1], pressure=int(sh('sysctl -n kern.memorystatus_vm_pressure_level')), swap=sh("sysctl -n vm.swapusage | sed 's/.*used = //;s/ .*//'"), free=sh("memory_pressure -Q | tail -1 | grep -o '[0-9]*%'"),
                       largest=sh("top -l 1 -o mem -n 4 -stats pid,mem,command | tail -4 | tr -s ' ' | tr '\\n' ';'"))
            OUT.open('a').write(json.dumps(row) + '\n')
        before, mark = now, time.time()
    time.sleep(.15)
