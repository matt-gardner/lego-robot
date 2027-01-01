"""Does an episode server answer? Uses the shared counter of requests, asks for two starts and forgets them. usage: server_alive.py SERVER STARTS.json"""
import json
import os
from pathlib import Path
import sys
import time

W = Path(__file__).parent
sys.path.insert(0, str(W))
import rollouts as r

server = Path(os.environ['LEGO_ROOT']) / 'data/collection-logs/episode-tests' / sys.argv[1]
shared = W / 'servers' / server.name
shared.mkdir(parents=True, exist_ok=True)
client, hello = r.client_class()(server, shared / 'client.json'), shared / 'server.json'
if not hello.exists():
    hello.write_text(json.dumps(dict(server=str(server), info=client.hello(timeout=30.))))
print('says', json.loads(hello.read_text())['info'], '| requests so far', client.changes)
rows, began, found = json.loads(Path(sys.argv[2]).read_text())[:2], time.time(), []
for i, row in enumerate(rows):
    client.add(f'alive{i}', row['trajectory'], row['late'])
while len(found) < len(rows) and time.time() - began < 90:
    found += client.prepared()
    time.sleep(.5)
print(f'{len(found)} of {len(rows)} answers in {time.time() - began:.0f} s:', [{k: v for k, v in a.items() if k in ('start', 'ready', 'refused')} for a in found])
for i in range(len(rows)):
    client.drop(f'alive{i}')
print('requests now', client.changes)
