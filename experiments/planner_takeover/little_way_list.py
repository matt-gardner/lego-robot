"""Which answers to draw less, from little_way.py's file. usage: little_way_list.py LITTLE.json OUT.json

``turns``: the answers that turn and hardly come nearer; ``stays_alone``: answers that stay whose scene keeps no turning answer without those, and that should go with them.
``further_off``: the same fault from 50 to 80 mm, for information.
"""
import json
from pathlib import Path
import sys

doc = json.loads(Path(sys.argv[1]).read_text())
rows, turns = doc['rows'], set(doc['recordings'])
keeps = {row['scene'] for row in rows if not row['stay'] and row['id'] not in turns}
hit = {row['scene'] for row in rows if row['id'] in turns}
alone = [row['id'] for row in rows if row['stay'] and row['scene'] in hit and row['scene'] not in keeps]
far = [row['id'] for row in rows if not row['stay'] and 50 < row['away_mm'] <= 80 and row['nearer_mm'] < 4]
Path(sys.argv[2]).write_text(json.dumps(dict(rule=doc['rule'], turns=sorted(turns), stays_alone=sorted(alone), further_off=sorted(far)), indent=1))
print(len(turns), 'turns in', len(hit), 'scenes;', len(alone), 'stays would be left without a turn, in', len({row['scene'] for row in rows if row['id'] in set(alone)}), 'scenes;', len(far), 'more from 50 to 80 mm')
for name in sorted({row['list'] for row in rows}):
    print(' ', name, sum(row['id'] in turns for row in rows if row['list'] == name), 'turns')
some = [row for row in rows if not row['stay'] and 25 <= row['away_mm'] <= 50]
print(len(some), 'turning answers begin 25 to 50 mm away')
