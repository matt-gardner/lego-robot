"""usage: held_as_states.py OUT   Makes OUT/audit/states from OUT/states of held_states.py or play_places.py, in the form that dagger_audit.py and rl_sheets2.sh read (ROOT=name of OUT, part ``audit``)."""
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
(out / 'audit/states').mkdir(parents=True, exist_ok=True)
for path in out.glob('states/*.json'):
    rows = json.loads(path.read_text())['rows']
    states = [dict(made=f"held: {row['held']}" if isinstance(row.get('held'), str) else f"{path.stem.split('-')[0]}: {row.get('stage')}", rows=[dict(saved=row.get('saved'), why=None if 'saved' in row else row['result'])], policy=dict(attempt=row['id'])) for row in rows if row.get('id')]
    (out / 'audit/states' / path.name).write_text(json.dumps(dict(states=states)))
