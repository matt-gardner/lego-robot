"""Whether answers with pieces laid aside may go on: exit code 0 while they are under LIMIT of the single hands of the last MINUTES (no distance sets, no hands after an empty closing, no lower ways). usage: peeled_singles.py LIMIT MINUTES"""
import json
import re
import sys
import time

limit, minutes = float(sys.argv[1]), float(sys.argv[2])
with open('/mnt/data/lego-planner-takeover/loop/answered.jsonl') as file:
    rows = [row for row in map(json.loads, file) if row.get('source') == 'mass' and time.time() - row['made_at'] < 60 * minutes and not row.get('line') and not re.search('-stand(551|601|900)-', row.get('recording_id') or '')]
peeled = sum('-stand301-' in row['recording_id'] for row in rows)
print(time.strftime('%H:%M:%S', time.gmtime()), f'laid aside {peeled} of {len(rows)} single hands in {minutes:.0f} min', flush=True)
sys.exit(peeled >= limit * max(len(rows), 1))
