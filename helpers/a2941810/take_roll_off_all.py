"""No roll before the piece is in view, for every grasp that turns 5 degrees or more before that; none at all for the 11 that never see it (coordinator, Dec 27, 07:11Z)."""
import json
from pathlib import Path
import sys

W, NEVER = Path(__file__).parent, 1_000_000  # A frame no recording reaches: the roll is left out throughout.
sys.path[:0] = [__import__('os').environ['CODES'] + '/code-seen/src']
from so101.control_model.blind_grasps import first_good_frames

names = {'ordinary': ('blind-ordinary-look-first-20261227/ordinary.json',), 'corrections': ('blind-round-4-B-look-first.json', 'blind-ordinary-look-first-20261227/corrections.json')}
eleven = set(json.loads((W / 'mixed-starts.json').read_text())['unknown'])
later = {rid for rid, row in json.loads((W / 'mixed-split.json').read_text()).items() if row['kind'] != 'at the start'}
assert len(eleven) == 11 and len(later) == 177
for part, files in names.items():
    table = json.loads((W / files[0]).read_text())
    before = sum(row['blind'] for row in table.values())
    turning = {rid for rid, row in table.items() if not row['blind'] and row['seen'] is not None and abs(row['done150']) >= 5}
    never = eleven & set(table)
    assert not any(table[rid]['blind'] for rid in never)
    for rid in turning:
        table[rid].update(blind=True, by='turns 5 degrees or more before seeing')
    for rid in never:
        table[rid].update(blind=True, seen=NEVER, by='never sees the piece well')
    for name in files:
        path = W / name
        path.with_suffix('.part').write_text(json.dumps(table))
        path.with_suffix('.part').replace(path)
    rest = [row for row in table.values() if not row['blind']]
    print(part, before, '->', sum(row['blind'] for row in table.values()), 'of', len(table), '| of the 177', len(turning & later), '| others', len(turning - later), '| never seeing', len(never), '| left with the roll: most degrees before seeing', max((abs(row['done150']) for row in rest if row['seen'] is not None), default=0), '; never seeing', sum(row['seen'] is None for row in rest), 'with turns up to', max((abs(row['turn'] or 0) for row in rest if row['seen'] is None), default=0))
    if part == 'corrections':
        print('the 11 turn', sorted(round(abs(table[rid]['turn'] or 0), 1) for rid in never))
print('the trainer reads', len(first_good_frames([W / files[-1] for files in names.values()])), 'grasps without early roll')
