"""Who uses the Mac's processors, every 15 s: the machine with the containers, my player with its render processes, the trainer, and what is idle. usage: cpu_log.py OUT.jsonl [MINUTES=60]"""
import json
import sys
import time

import psutil

GROUPS = dict(containers='OrbStack Helper', player='validate.py', trainer='so101.train_entity_sim')
seen, end = {}, time.time() + 60 * float(sys.argv[2] if len(sys.argv) > 2 else 60)
psutil.cpu_times_percent()
while time.time() < end:
    found, number, started = dict.fromkeys(GROUPS, 0.), dict.fromkeys(GROUPS, 0), time.time()
    now = {}
    for p in psutil.process_iter(['pid', 'cmdline', 'ppid', 'create_time']):
        line = ' '.join(p.info['cmdline'] or [])
        group = next((g for g, word in GROUPS.items() if word in line and ('python' in line or g == 'containers') and 'cpu_log' not in line), None)
        if group is None:
            try:  # Render processes only name multiprocessing; their parent tells.
                parent = ' '.join(p.parent().cmdline()) if 'multiprocessing' in line and p.parent() else ''
            except psutil.Error:
                parent = ''
            group = next((g for g, word in GROUPS.items() if word in parent and 'python' in parent), None)
        if group is None:
            continue
        try:
            t = p.cpu_times()
        except psutil.Error:
            continue
        key = p.info['pid'], p.info['create_time']
        now[key] = t.user, t.system, started
        number[group] += 1
        if key in seen:
            before = seen[key]
            found[group] += (t.user + t.system - before[0] - before[1]) / (started - before[2])
    whole = psutil.cpu_times_percent()
    if seen:
        with open(sys.argv[1], 'a') as file:
            file.write(json.dumps(dict(t=round(started, 1), at=time.strftime('%H:%M:%S', time.gmtime(started)), cores={g: round(v, 1) for g, v in found.items()}, processes=number, user=whole.user, system=whole.system, idle=whole.idle)) + '\n')
    seen = now
    time.sleep(15)
