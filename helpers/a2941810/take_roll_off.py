"""Takes the roll loss (before `seen`) off the older grasps that split_mixed.py found at the very start of a look-first one."""
import json
from pathlib import Path

W = Path(__file__).parent
chosen = {rid: row for rid, row in json.loads((W / 'mixed-split.json').read_text()).items() if row['kind'] == 'at the start'}
assert 0 < len(chosen) <= 100 and {row['file'] for row in chosen.values()} == {'blind-round-4-B-look-first.json'}
path = W / 'blind-round-4-B-look-first.json'
table = json.loads(path.read_text())
before = sum(row['blind'] for row in table.values())
for rid in chosen:
    assert not table[rid]['blind'] and type(table[rid]['seen']) is int
    table[rid].update(blind=True, by='same start as a look-first grasp')
assert sum(row['blind'] for row in table.values()) == before + len(chosen)
for target in (path, W / 'blind-ordinary-look-first-20261227/corrections.json'):  # The second is where the run reads it.
    part = target.with_suffix('.part')
    part.write_text(json.dumps(table))
    part.replace(target)
print('roll taken off', len(chosen), 'older ones |', before, '->', before + len(chosen), 'of', len(table))
