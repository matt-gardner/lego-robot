"""Whether answers with pieces laid aside may go on: exit code 0 while they are under LIMIT of the mass answers of the last MINUTES. usage: peeled_share.py LIMIT MINUTES"""
import json
import sys
import time

limit, minutes = float(sys.argv[1]), float(sys.argv[2])
with open('/mnt/data/lego-planner-takeover/loop/answered.jsonl') as file:
    rows = [row for row in map(json.loads, file) if row.get('source') == 'mass' and time.time() - row['made_at'] < 60 * minutes]
peeled = sum(bool(row.get('peeled')) for row in rows)
print(time.strftime('%H:%M:%S'), f'laid aside {peeled} of {len(rows)} in {minutes:.0f} min', flush=True)
sys.exit(peeled >= limit * max(len(rows), 1))
