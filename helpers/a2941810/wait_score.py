"""Waits until the round has COUNT scorings of its own (the opening one counts) or its trainer has ended, then prints them side by side. usage: wait_score.py NAME COUNT PID"""
import json, os, sys, time
from pathlib import Path
name, count, pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = Path(os.environ['LEGO_ROOT']) / 'outputs' / name / 'training' / 'sft_training.json'


def alive():
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


while True:
    going = alive()  # Before reading, so that the last write is not missed.
    try:
        log = json.loads(f.read_text())
    except json.JSONDecodeError:
        time.sleep(3)
        continue
    own = [m for m in log['validation'] if m['step'] >= 13033]
    if len(own) >= count or not going:
        break
    time.sleep(10)
for m in own:
    e = m['action_error']
    c = e['by_command']
    print(m['step'], 'error', round(e['arm_degrees'], 2), {k: round(v['arm_degrees'], 2) for k, v in c.items()}, 'action loss', round(m['components']['action_loss'], 4))
    print('   spread', m['panel steady']['steady']['spread_deg'], '| parting far', m['panel far']['separation'], 'near', m['panel near']['separation'], '| same state', m['same_state']['separation'], 'mm', m['same_state']['error_mm'])
s = log['steps'][-20:]
print('at', log['steps'][-1]['step'], 's per step', round((s[-1]['completed_at'] - s[0]['completed_at']) / (len(s) - 1), 2), '|', log.get('stopped_because'), '|', log['status'], '| trainer', 'running' if alive() else 'ended', time.strftime('%T'))
