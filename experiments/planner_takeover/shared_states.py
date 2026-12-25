"""Grasp starts from the states that the evaluation of view, place and push uses. usage: shared_states.py STATES_FOLDER OUT.json"""
import json
from pathlib import Path
import sys

starts = []
for path in sorted(Path(sys.argv[1]).glob('*.json')):
    for state in json.loads(path.read_text())['states']:
        if state['pressed'] or state['lifted']:
            continue
        starts.append(dict(name=state['id'], state_id=state['id'], recording=state['recording'], late=state['late'], motion=None, moment=state['late']['phase'],
                           decision=0 if state['late']['phase'] in ('settle', 'approach') else 2))
Path(sys.argv[2]).write_text(json.dumps(starts))
print(len(starts), 'starts')
