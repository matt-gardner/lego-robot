"""Has a server prepare a list of starts, without model or GPU. The player goes on from the same state (servers/SERVER).
usage: add_starts.py SERVER STARTS.json evaluation|training [UNTIL HH:MM UTC today]      What is not prepared by then is withdrawn and can be added again later."""
import calendar
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import rollouts as r

name, rows, mode = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), sys.argv[3]
day = time.gmtime()
until = calendar.timegm((day.tm_year, day.tm_mon, day.tm_mday, *map(int, sys.argv[4].split(':')), 0)) if len(sys.argv) > 4 else float('inf')
server, state = r.ROOT / 'data/collection-logs/episode-tests' / name, r.H / 'servers' / name
state.mkdir(parents=True, exist_ok=True)
client, hello, known = r.client_class()(server, state / 'client.json'), state / 'server.json', state / 'starts.json'
if not hello.exists():
    hello.write_text(json.dumps(dict(server=str(server), info=client.hello())))
info = json.loads(hello.read_text())['info']
assert info['mode'] == mode, info
if mode == 'evaluation':  # The main measure first. A training list is mixed already and played in its order.
    rows.sort(key=lambda row: (row['command'] != 'grasp', row['test_kind'] == 'late'))
asked = json.loads(known.read_text()) if known.exists() else {}
r.say(name, info, len(rows), 'wanted,', len(asked), 'known')
for row in rows:
    if row['name'] not in asked:
        client.add(row['name'], row['trajectory'], row['late'], row.get('limit_s'))
        asked[row['name']] = 'asked'
known.write_text(json.dumps(asked))
told = 0
while left := [start for start, state_ in asked.items() if state_ == 'asked']:
    for answer in client.prepared():
        asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
        known.write_text(json.dumps(asked))
    if (server / 'STOPPED').exists():
        raise SystemExit('the server has ended: ' + (server / 'STOPPED').read_text())
    if time.time() > until:
        for start in left:
            if asked[start] == 'asked':
                client.drop(start)
                del asked[start]
        known.write_text(json.dumps(asked))
        r.say('out of time,', len(left), 'withdrawn')
        break
    if len(asked) - len(left) >= told + 50:
        told = len(asked) - len(left)
        r.say(told, 'done')
    time.sleep(1)
r.say(name, sum(v == 'ready' for v in asked.values()), 'ready;', {k: v[:120] for k, v in asked.items() if v.startswith('refused')} or 'none refused')
