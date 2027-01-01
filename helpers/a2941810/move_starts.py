"""Moves the starts of a list that a server has not prepared yet to a second list: STARTS.json[FROM:] leaves SERVER, and OUT.json holds them for another server's add_starts.py.
Only when no add_starts.py runs for SERVER. usage: move_starts.py SERVER STARTS.json FROM OUT.json"""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import rollouts as r

name, rows, first, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3]), Path(sys.argv[4])
assert subprocess.run(['pgrep', '-f', f'add_starts.py {name} '], capture_output=True).returncode == 1, 'add_starts.py still runs'
server, state = r.ROOT / 'data/collection-logs/episode-tests' / name, r.H / 'servers' / name
client, known = r.client_class()(server, state / 'client.json'), state / 'starts.json'
asked = json.loads(known.read_text())
for answer in client.prepared():
    asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
moved = [row for row in rows[first:] if asked.get(row['name'], 'asked') == 'asked']
for row in moved:
    if row['name'] in asked:
        client.drop(row['name'])
        del asked[row['name']]
known.write_text(json.dumps(asked))
out.write_text(json.dumps(moved, indent=1))
print(len(moved), 'moved;', len(asked), 'stay,', sum(v == 'ready' for v in asked.values()), 'ready')
