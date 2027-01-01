"""The no-roll lists of a run whose corrections got new sets: the winner's, plus those of the new grasps; every window that begins before `seen` teaches no roll (coordinator, Dec 27).
usage: merge_seen.py SET SEEN.json ...      SET below data/corrections; SEEN: {recording id: {"seen": frame or null, "closes": frame, "start": frame}}. Writes W/blind-SET/."""
import json
import os
from pathlib import Path
import sys

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
store = DATA / 'corrections' / sys.argv[1] / 'sft'
rows = json.loads((store / 'revisions' / json.loads((store / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())['recordings']
known = json.loads((W / 'blind-of-g/corrections.json').read_text())
if os.environ.get('BEFORE') and (W / os.environ['BEFORE']).exists():  # The list of the set this one was made from.
    known.update(json.loads((W / os.environ['BEFORE']).read_text()))
new = {}
for file in sys.argv[2:]:
    data = json.loads(Path(file).read_text())
    new.update(data.get('recordings', data))
grasps = {rid for rid, row in rows.items() if row['command'] == 'grasp'}
missing = grasps - set(known) - set(new)
assert not missing, f'{len(missing)} new grasps without a frame of seeing, such as {sorted(missing)[:3]}'
table = {rid: dict(known.get(rid) or new[rid]) for rid in sorted(grasps)}
for rid, row in table.items():
    assert row['seen'] is None or type(row['seen']) is int, rid
    row['blind'] = bool(row.get('blind')) or row['seen'] is not None
ordinary = json.loads((W / 'blind-of-g/ordinary.json').read_text())
for row in ordinary.values():
    row['blind'] = bool(row['blind']) or row['seen'] is not None
out = W / f'blind-{sys.argv[1]}'
out.mkdir()
(out / 'corrections.json').write_text(json.dumps(table))
(out / 'ordinary.json').write_text(json.dumps(ordinary))
(out / 'heldout.json').write_bytes((W / 'blind-of-g/heldout.json').read_bytes())
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.control_model.blind_grasps import first_good_frames
print(len(grasps), 'grasps,', len(grasps - set(known)), 'new; without early roll', len(first_good_frames([out / 'corrections.json'])), '| never seen, roll taught:', sum(not row['blind'] for row in table.values()), '| ordinary', len(first_good_frames([out / 'ordinary.json'])), 'of', len(ordinary))
