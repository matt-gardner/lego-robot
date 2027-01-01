"""Puts a server's starts in order after two clients of mine wrote to it at once (Dec 31, loop-rc6): drops everything asked for, drains the answers, forgets it on this side. Only when nothing plays. usage: fresh_starts.py SERVER"""
import json
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import rollouts as r

name = sys.argv[1]
server, state = r.ROOT / 'data/collection-logs/episode-tests' / name, r.H / 'servers' / name
client, known = r.client_class()(server, state / 'client.json'), state / 'starts.json'
for file in server.glob('change-*.npz'):
    if int(file.stem.split('-')[1]) >= client.changes:  # Of the other client, under numbers this one has not reached.
        file.unlink()
asked = json.loads(known.read_text())
for start in asked:
    client.drop(start)
quiet = time.time()
while time.time() - quiet < 20:
    if client.prepared():
        quiet = time.time()
    time.sleep(1)
known.write_text('{}')
print('dropped', len(asked), 'changes sent', client.changes, 'left in the folder', sorted(f.name for f in server.glob('*'))[:5])
