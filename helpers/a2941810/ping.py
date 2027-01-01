"""A word to every server, so that it does not end after two hours of silence. usage: ping.py SERVER ...      Only while no player uses them."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import rollouts as r

for name in sys.argv[1:]:
    server, state = r.ROOT / 'data/collection-logs/episode-tests' / name, r.H / 'servers' / name
    client = r.client_class()(server, state / 'client.json')
    client.drop('nothing')
    print(name, 'STOPPED' if (server / 'STOPPED').exists() else 'told', json.loads((state / 'client.json').read_text()))
