"""Joins scenes lists of r4_scenes.py into one and says what kind each scene is. usage: join_scenes.py OUT.json KIND=LIST.json [KIND=LIST.json ...]

KIND: ``turned`` (one answer stays, one turns 15 degrees or more) or ``small`` (a standing hand that is nearly right). Each scene gets ``kind``; publish_scenes.py makes one set of it.
Stops when a recording comes twice.
"""
from collections import Counter
import json
from pathlib import Path
import sys

scenes, rules = [], {}
for item in sys.argv[2:]:
    kind, _, path = item.partition('=')
    report = json.loads(Path(path).read_text())
    rules[kind] = report['rules']
    scenes += [dict(scene, kind=kind, made_in=scene['set']) for scene in report['scenes']]
twice = [name for name, count in Counter(entry['id'] for scene in scenes for entry in scene['recordings']).items() if count > 1]
assert not twice, twice
Path(sys.argv[1]).write_text(json.dumps(dict(rules=rules, scenes=scenes), indent=0))
print(len(scenes), 'scenes,', sum(len(scene['recordings']) for scene in scenes), 'recordings,', len({scene['pile'] for scene in scenes}), 'piles,', len({(scene['pile'], scene['target']) for scene in scenes}), 'pieces;', dict(Counter((scene['kind'], scene['recordings'][0]['turned']) for scene in scenes)))
