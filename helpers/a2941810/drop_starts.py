"""Gives back the starts of finished rounds, so that the server's memory is free for the ones to come (Dec 31: 34 attempts lost at 10.7 of 12 GB). Only when nothing plays. usage: drop_starts.py SERVER PREFIX ...     e.g. loop-1- loop-2- p4-"""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import rollouts as r

name, *prefixes = sys.argv[1:]
assert prefixes and all(len(p) > 2 for p in prefixes)
assert not subprocess.run(['pgrep', '-f', 'validate.py play'], capture_output=True).stdout, 'something plays'
state = r.H / 'servers' / name
client, known = r.client_class()(r.ROOT / 'data/collection-logs/episode-tests' / name, state / 'client.json'), state / 'starts.json'
asked = json.loads(known.read_text())
gone = [start for start in asked if start.startswith(tuple(prefixes))]
for start in gone:
    if asked[start] == 'ready':
        client.drop(start)
    del asked[start]
known.write_text(json.dumps(asked))
print(name, 'dropped', len(gone), 'left', len(asked))
