"""Which old recordings a list of scenes answered again replaces. usage: replaces.py SCENES.json OUT.json TABLE.json OLD.json [OLD.json ...]

Every scene gets ``replaces``: the ids of all old recordings of the scene of that name, those that stay included. TABLE: old id -> new id of the answer to the same hand, or null if that has none now (the old one goes all the same).
Scenes with an answer that came out as before, or that are in no OLD list, are left out. Stops if a hand does not begin where it did.
"""
import json
from pathlib import Path
import sys

import numpy as np

report = json.loads(Path(sys.argv[1]).read_text())
old = {}
for path in sys.argv[4:]:
    for scene in json.loads(Path(path).read_text())['scenes']:
        old.setdefault(scene['scene'], []).extend(scene['recordings'])


def begins(entry):
    folder = Path(entry['folder'])
    correction = json.loads((folder / 'trajectory.json').read_text())['correction']
    with np.load(folder / 'motion.npz') as motion:
        return correction['attempt'], motion['tick_joint_positions_rad'][:correction['decision_tick']]


table, scenes = {}, []
for scene in report['scenes']:
    if not old.get(scene['scene']):
        continue  # The old scene was never in a list.
    if {entry['id'] for entry in old[scene['scene']]} & {entry['id'] for entry in scene['recordings']}:
        continue  # An answer came out as before, to the bit: the hand is too far beside the piece for the new way. The old scene stays.
    scenes.append(scene)
    new = {name: (entry, joints) for entry in scene['recordings'] for name, joints in [begins(entry)]}
    for entry in old[scene['scene']]:
        name, joints = begins(entry)
        same = new.get(name)
        assert same is None or np.array_equal(same[1], joints), f'{name} does not begin as before'
        table[entry['id']] = same and same[0]['id']
    scene['replaces'] = sorted(entry['id'] for entry in old[scene['scene']])
print(len(report['scenes']) - len(scenes), 'scenes left out, as an answer is the same as before or the old scene is in no list')
report['scenes'] = scenes
Path(sys.argv[2]).write_text(json.dumps(report, indent=0))
Path(sys.argv[3]).write_text(json.dumps(table, indent=1))
print(len(report['scenes']), 'scenes replace', len(table), 'old recordings,', sum(value is None for value in table.values()), 'of them without a new answer')
