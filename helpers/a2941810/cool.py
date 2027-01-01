"""Stops my GPU jobs when the machine sleeps or overheats. Start it beside every GPU job. usage: cool.py LOG.jsonl [RUN-BELOW-OUTPUTS] [--most-c 100]
Any system sleep since the start counts, whatever its reason: none belongs into a running job. Trainers get their STOP file (they save and end), players rollouts_off
(they give everything back). What still runs after 60 s is ended, but only the processes named here, looked up again by their command line. Writes temperature and fans every 5 s."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

W = Path(__file__).parent
MINE = 'so101.train_entity_sim', str(W / 'validation'), 'score4.py scores', 'control_seen.py', 'steady_seen.py', 'render_panel.py', 'rl_sft.py', 'play_worker.py'
parser = argparse.ArgumentParser()
parser.add_argument('log', type=Path)
parser.add_argument('run', nargs='?')
parser.add_argument('--most-c', type=float, default=100.)
args = parser.parse_args()
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
slept = lambda: subprocess.run(['sysctl', '-n', 'kern.sleeptime'], capture_output=True, text=True).stdout.strip()


def mine():
    found = []
    for p in psutil.process_iter(['cmdline']):
        line = p.info['cmdline'] or []
        if line and 'python' in line[0] and any(name in ' '.join(line) for name in MINE):
            found.append(p)
    return found


before, hot, idle, clock = slept(), 0, 0, (time.time(), time.monotonic())
say('watches the heat; last sleep so far', before[-24:])
while True:
    heat = json.loads(subprocess.run([str(W / 'heat')], capture_output=True, text=True).stdout or '{}')
    with args.log.open('a') as file:
        file.write(json.dumps(dict(t=round(time.time(), 1), load=round(os.getloadavg()[0], 1), **heat)) + '\n')
    hot = hot + 1 if heat.get('max_c', 0) > args.most_c else 0
    fans = [f['rpm'] for f in heat.get('fans', [])]
    idle = idle + 1 if heat.get('max_c', 0) > 85 and fans and max(fans) < 1200 else 0  # Hot for half a minute, and the fans don't answer.
    lost = (time.time() - clock[0]) - (time.monotonic() - clock[1])  # The second clock stands still while the machine sleeps.
    why = f'the machine slept ({lost:.0f} s lost)' if slept() != before or lost > 3 else f"{heat['max_c']} C at {heat['hottest']}" if hot >= 3 else f"{heat['max_c']} C with the fans at {fans}" if idle >= 6 else None
    if why:
        say('THERMAL STOP:', why, heat)
        if args.run:
            (Path(os.environ['LEGO_ROOT']) / 'outputs' / args.run / 'training/STOP').write_text('heat: ' + why + '\n')
        (W / 'rollouts_off').touch()
        (W / 'THERMAL-STOP').write_text(time.strftime('%F %T ') + why + '\n')  # No script of mine starts a GPU job while this exists.
        until = time.monotonic() + 60
        while mine() and time.monotonic() < until:
            time.sleep(1)
        for p in mine():
            say('ends', p.pid, ' '.join(p.cmdline())[:120])
            p.terminate()
        break
    time.sleep(5)
