"""Sends the stored commands of played attempts to another episode server and compares the motion. No model, no GPU.
usage: replay_server.py SERVER PLAYED-FOLDER COUNT"""
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import numpy as np
import rollouts as r

W = Path(__file__).parent
server, played, count = Path(os.environ['LEGO_ROOT']) / 'data/collection-logs/episode-tests' / sys.argv[1], W / sys.argv[2], int(sys.argv[3])
state = W / 'servers' / sys.argv[1]
state.mkdir(parents=True, exist_ok=True)
client, hello = r.client_class()(server, state / 'client.json'), state / 'server.json'
if not hello.exists():
    hello.write_text(json.dumps(dict(server=str(server), info=client.hello())))
info = json.loads(hello.read_text())['info']
print(info)
rows = [json.loads(x) for x in open(played / 'attempts.jsonl')]
rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))[:count]]
known = state / 'starts.json'
asked = json.loads(known.read_text()) if known.exists() else {}
for row in rows:
    if row['start'] not in asked:
        client.add(row['start'], row['trajectory'], row['late'])
        asked[row['start']] = 'asked'
while any(asked[row['start']] == 'asked' for row in rows):
    for answer in client.prepared():
        asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
    known.write_text(json.dumps(asked))
    time.sleep(.2)
print({row['start']: asked[row['start']] for row in rows if asked[row['start']] != 'ready'} or 'all starts ready')
tag, running, waiting = f'r{int(time.time())}', {}, list(rows)
worst, since_ok, same = 0., True, 0
while waiting or running:
    for slot in range(info['slots']):
        if slot not in running and waiting and slot not in client.waiting:
            row = waiting.pop()
            running[slot] = dict(row=row, plan=np.load(played / 'decisions' / f"{row['attempt']}.npz"), at=0, worst=0., frames=0)
            client.begin(slot, f'{tag}-{len(waiting)}', row['start'])
    for slot, said, arrays in client.answers():
        one = running[slot]
        if 'refused' in said:
            raise SystemExit(said['refused'])
        if 'ended' in said:
            now, was = said['ended'], one['row']['outcome']
            keys = [k for k in ('success', 'failure', 'furthest', 'measured', 'progress') if now.get(k) != was.get(k)]
            same += not keys and one['worst'] == 0
            print(one['row']['start'], 'success', was['success'], '->', now['success'], '| decisions', one['at'], 'of', len(one['plan']['time_s']), '| largest difference of what was applied before a decision, rad', one['worst'], '| outcome fields that differ', keys, '| observations sent', one['frames'], flush=True)
            del running[slot]
            continue
        z, i = one['plan'], one['at']
        one['worst'] = max(one['worst'], float(np.nanmax(np.abs(arrays['previous_applied'][-1] - z['applied_before_rad'][i]))), abs(float(arrays['time_s'][-1]) - float(z['time_s'][i])))
        one['frames'] += len(arrays['since_joints'])
        since_ok &= np.array_equal(arrays['since_joints'][-1], arrays['joints'][-1]) and np.array_equal(arrays['since_arm'][-1], arrays['arm_poses'][-1]) and one['frames'] == round(float(arrays['time_s'][-1]) * 30) + 1
        client.act(slot, said['episode'], z['plan_rad'][i][:16])
        one['at'] += 1
    time.sleep(.01)
print('identical', same, 'of', len(rows), '| every observation came exactly once', since_ok)
