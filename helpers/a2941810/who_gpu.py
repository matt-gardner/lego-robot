"""Who uses the GPU and the processors now, over some seconds. usage: who_gpu.py [SECONDS]"""
import subprocess
import sys
import time

import psutil

from attempts import gpu_seconds

wait = float(sys.argv[1]) if len(sys.argv) > 1 else 30
cpu = lambda: {p.pid: sum(p.info['cpu_times'][:2]) for p in psutil.process_iter(['cpu_times']) if p.info['cpu_times']}
a, c, began = gpu_seconds(), cpu(), time.time()
time.sleep(wait)
b, d, took = gpu_seconds(), cpu(), time.time() - began
name = lambda pid: subprocess.run(['ps', '-o', 'ppid=,etime=,command=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()[-110:]
print('GPU share:')
for pid, s in sorted(((p, (b[p] - a.get(p, 0)) / took) for p in b), key=lambda x: -x[1])[:10]:
    print(f'  {pid} {s:.0%} {name(pid)}')
print('processors:')
for pid, s in sorted(((p, (d[p] - c.get(p, 0)) / took) for p in d), key=lambda x: -x[1])[:8]:
    print(f'  {pid} {s:.1f} cores {name(pid)}')
