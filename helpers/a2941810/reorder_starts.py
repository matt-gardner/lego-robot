"""Puts a server's starts in another order while it prepares them: piles over 90 pieces go to the end, but 15 % of them stay spread over the front (coordinator, Dec 27).
What is ready stays, and so does the start in work. Only when no add_starts.py runs for SERVER. The new order is written to OUT.json, for add_starts.py.
usage: reorder_starts.py SERVER STARTS.json OUT.json [FROM-OTHER-HALF.json]      with the fourth: every second waiting start leaves this server and is written there"""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import rollouts as r

BIG, EARLY = 90, .15
name, rows, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
assert subprocess.run(['pgrep', '-f', f'add_starts.py {name} '], capture_output=True).returncode == 1, 'add_starts.py still runs'
server, state = r.ROOT / 'data/collection-logs/episode-tests' / name, r.H / 'servers' / name
client, known = r.client_class()(server, state / 'client.json'), state / 'starts.json'
asked = json.loads(known.read_text())
for answer in client.prepared():
    asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
waiting = [row for row in rows if asked.get(row['name'], 'asked') == 'asked']
work, waiting = waiting[:1], waiting[1:]


def ordered(rows):
    big, small = [row for row in rows if row['pieces'] > BIG], [row for row in rows if row['pieces'] <= BIG]
    early = big[:round(EARLY * len(big))]
    place = {row['name']: i / max(1, len(small)) for i, row in enumerate(small)} | {row['name']: (i + .5) / len(early) for i, row in enumerate(early)}
    return sorted(small + early, key=lambda row: place[row['name']]) + big[len(early):], len(early), len(big)


other = []
if len(sys.argv) > 4:
    waiting, other = waiting[::2], waiting[1::2]
    other, *_ = ordered(other)
    Path(sys.argv[4]).write_text(json.dumps(other, indent=1))
waiting_now, early, big = ordered(waiting)
for row in waiting_now + other:
    if row['name'] in asked:
        client.drop(row['name'])
        del asked[row['name']]
known.write_text(json.dumps(asked))
done = [row for row in rows if row['name'] in asked and row not in work]
out.write_text(json.dumps(done + work + waiting_now, indent=1))
print(name, sum(v == 'ready' for v in asked.values()), 'ready; in work', [(row['command'], row['pieces']) for row in work], '| then', len(waiting_now), 'of which over 90 pieces:', big, 'and', early, 'of these early |', len(other), 'for another server')
print('  next', [(row['command'], row['pieces']) for row in waiting_now[:8]])
