"""The standing numbers of the parallel loop (coordinator, Dec 31 21:51Z): speed, where a step's time goes, how long from a failure to its first lesson, memory. One line for the time since the last one.
CPU, seconds. usage: loop_numbers.py OUT [MINUTES]      appends to OUT/numbers.jsonl and prints it"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

W, L = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'loop'
lines = lambda f: [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
three = lambda x: dict(median=round(float(np.median(x)), 1), most_90=round(float(np.percentile(x, 90)), 1), of=len(x)) if len(x) else None


def footprint(pid):
    """GB, as macOS counts it, graphics memory included. Asked of the kernel: the program `footprint` halts the process it looks at (the trainer stood still for 22 s, Dec 31 13:53 PST)."""
    sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
    from so101.control_model.dense_render_memory import footprint as asked
    return asked(int(pid)) / 1e9


def main():
    out, now = Path(sys.argv[1]), time.time()
    before = lines(out / 'numbers.jsonl')
    since = now - 60 * float(sys.argv[2]) if len(sys.argv) > 2 else before[-1]['at_s'] if before else now - 1800
    hours, steps = (now - since) / 3600, []
    for row in lines(out / 'log.jsonl'):  # A line tells the hour only; today's or yesterday's.
        at = time.mktime(time.strptime(time.strftime('%Y-%m-%d ') + row['at'], '%Y-%m-%d %H:%M:%S'))
        at -= 86400 * (at > now + 60)
        if at > since:
            steps.append((at, row))
    plays = [line for line in lines(L / 'plays/attempts.jsonl') if line['played_at'] > since]
    all_plays = {line['attempt']: line for line in lines(L / 'plays/attempts.jsonl')}
    busy = [int(line.split()[1]) for line in (W / 'gpu-busy.log').read_text().splitlines() if len(line.split()) == 2 and int(line.split()[0]) > since]
    about = json.loads((out / 'fresh.json').read_text())['about'] if (out / 'fresh.json').exists() else {}
    own = [a for a in about.values() if a.get('source') == 'play' and a.get('from_attempt') in all_plays and a.get('taken_at', 0) > since]
    fail = lambda a: all_plays[a['from_attempt']]['played_at']
    mean = lambda key: round(float(np.mean([row[key] for _, row in steps if key in row])), 1) if any(key in row for _, row in steps) else None
    whole, pictures, beside = mean('sft_took_s'), mean('waited_for_pictures_s'), mean('plays_took_s') or 0.
    pid = next(iter(subprocess.run(['pgrep', '-f', f'venv/bin/python .*loop.py .*{out.name}$'], capture_output=True, text=True).stdout.split()), None)
    memory = {}
    if pid:
        children = subprocess.run(['pgrep', '-P', pid], capture_output=True, text=True).stdout.split()
        memory = dict(trainer=round(footprint(pid), 1), helpers=[round(footprint(p), 1) for p in children], graphics=steps[-1][1].get('graphics_gb') if steps else None)
        memory['together'] = round(memory['trainer'] + sum(memory['helpers']), 1)
    swap = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout.split()
    outs = next(int(line.split()[-1].strip('.')) for line in subprocess.run(['vm_stat'], capture_output=True, text=True).stdout.splitlines() if line.startswith('Swapouts'))
    row = dict(at=time.strftime('%FT%TZ', time.gmtime()), at_s=int(now), minutes=round(60 * hours, 1), step=steps[-1][1]['step'] if steps else None, steps_an_hour=round(3600 * len(steps) * 20 / sum(r['took_s'] for _, r in steps)) if steps else None,
               plays_an_hour=round(len(plays) / hours), gpu_busy_percent=round(float(np.mean(busy)), 1) if busy else None, step_s=whole and dict(whole=whole, pictures=pictures, plays=beside, learning=round(whole - (pictures or 0.) - beside, 1)),
               minutes_failure_to_answer=three([(a['made_at'] - fail(a)) / 60 for a in own]), minutes_answer_to_taken=three([(a['taken_at'] - a['made_at']) / 60 for a in own]), minutes_failure_to_first_lesson=three([(a['first_drawn_at'] - fail(a)) / 60 + 8 * (whole or 20.) / 60 for a in own if a.get('first_drawn_at')]),
               memory_gb=memory, swap_mib=float(swap[5].strip('M')), swapouts_since_start=outs - 7164715)
    with (out / 'numbers.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row, indent=1))


if __name__ == '__main__':
    main()
