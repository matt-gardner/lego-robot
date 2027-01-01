"""The cleaned corrections with look-first grasps in place of blind ones, as a set of its own. The base stays as it is.
usage: build_look_corrections.py REMAKE-FOLDER BASE DEST LEAVE-OUT.json      LEAVE-OUT: same-as-ordinary.json; those whose ordinary grasp has a look-first version go.

A new one inherits moment, share and group of the one it replaces. Writes W/blind-DEST.json for the no-roll rule: the new ones up to their `seen`."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src', os.environ['CODES'] + '/code-seen/scripts']
from so101.corrections import beginning, open_main, publish_corrections
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory
from detours import without

say = lambda *a: print(time.strftime('%T'), *a, flush=True)
lines = lambda p: [line.split()[0] for line in p.read_text().splitlines() if line.strip() and not line.startswith('#')]
remake, base, dest = Path(sys.argv[1]), DATA / 'corrections' / sys.argv[2], DATA / 'corrections' / sys.argv[3]
source = Path(os.environ['LEGO_PLANNER']) / 'corrections/grasp-look-first-corrections-20261227/trajectories'
scratch = DATA / 'corrections' / f'{sys.argv[3]}-new-part'
assert not dest.exists() and not scratch.exists(), 'choose a new name'
report = json.loads((base / 'sft/revisions' / current(base / 'sft') / 'collection.json').read_text())
use, about, replaced = lines(remake / 'use.txt'), json.loads((remake / 'use.json').read_text()), set(lines(remake / 'replaced.txt'))
twice = {rid for rid, row in json.loads(Path(sys.argv[4]).read_text()).items() if row['look_first']}
use, replaced = without(remake, use, about, replaced)
rows, notes = report['recordings'], report['corrections']
assert Counter(about[rid]['old_id'] for rid in use) == Counter(replaced) and replaced <= set(rows) and not replaced & twice and not set(use) & set(rows)
assert all(rows[rid]['command'] == 'grasp' for rid in replaced | twice & set(rows))
for rid in use:
    link = scratch / 'trajectories' / about[rid]['trajectory']
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to((source / about[rid]['trajectory']).resolve())
main = open_main(DATA)
assert report['made_for'] == main.revision
new, refused = publish_corrections(scratch, main, newest={}, stays={})
new = new.report
say('checked', len(use), '| used', len(new['recordings']), '| refused', dict(Counter(refused.values())))
assert set(new['recordings']) == set(use)
lost = Counter()
for rid in use:
    old = about[rid]['old_id']
    entry, before = new['corrections'][rid], notes[old]
    a, b = (load_trajectory(folder) for folder in (scratch / 'trajectories' / about[rid]['trajectory'], base / 'trajectories' / rows[old]['trajectory']))
    assert a.command['target_index'] == b.command['target_index'] and a.doc['pile_sha256'] == b.doc['pile_sha256']
    lost['decision at the same tick' if entry['decision_tick'] == before['decision_tick'] else 'another tick'] += 1
    for key in ('moment', 'newest', 'set', 'attempt'):  # The draw counts attempts, so a name of its own would make it come up more often.
        entry.pop(key, None)
        if key in before:
            entry[key] = before[key]
    if before.get('same_state') and beginning(a) == beginning(b):
        entry['same_state'] = before['same_state']
        lost['group kept, same beginning'] += 1
    else:
        lost['its own group'] += 1
    entry['look_first'] = old
out = replaced | twice & set(rows)
names = {rows[rid]['trajectory'] for rid in out}
for part in ('recordings', 'corrections', 'jumping_windows'):
    report[part] = {rid: value for rid, value in report[part].items() if rid not in out} | new[part]
report['segments'] = {key: spec for key, spec in report['segments'].items() if spec['trajectory'] not in names} | new['segments']
report['train_segments'] = sorted(report['segments'])
report['summary'].update(train_segments=len(report['train_segments']), recordings=len(report['recordings']))
held = {main.report['segments'][k]['trajectory'] for k in main.report['validation_segments']}
coming = upcoming_piles(DATA / 'sft')
shas = {r['pile_sha256'] for r in main.report['reserved_entries']} | {r['pile_sha256'] for r in main.report['recordings'].values() if r['trajectory'] in held} | set(main.report['validation_piles'].values()) | set(coming.values())
assert not [rid for rid, row in report['recordings'].items() if row['pile_sha256'] in shas], 'LEAK'
for row in report['recordings'].values():
    link = dest / 'trajectories' / row['trajectory']
    link.parent.mkdir(parents=True, exist_ok=True)
    folder = scratch / 'trajectories' / row['trajectory']
    link.symlink_to((folder if folder.exists() else base / 'trajectories' / row['trajectory']).resolve())
body = (json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + '\n').encode()
revision = hashlib.sha256(body).hexdigest()
folder = dest / 'sft/revisions' / revision
folder.mkdir(parents=True)
(folder / 'collection.json').write_bytes(body)
view = SftView(folder)
for key in new['segments']:
    view.segment(key)
(dest / 'sft/CURRENT.json').write_text(json.dumps(dict(revision=revision)))
shutil.rmtree(scratch)  # Links only.
blind = {rid: row for rid, row in json.loads((W / 'blind-of-g/corrections.json').read_text()).items() if rid not in out}
blind |= {rid: dict(blind=True, look_first=True, **{k: about[rid][k] for k in ('seen', 'start', 'closes', 'turn')}) for rid in use}
grasps = [rid for rid, row in report['recordings'].items() if row['command'] == 'grasp']
assert set(grasps) <= set(blind)
(W / f'blind-{sys.argv[3]}.json').write_text(json.dumps(blind))
say(dict(lost))
say('replaced', len(use), '| left out', len(twice & set(rows)), '| stay', len(report['recordings']), Counter(row['command'] for row in report['recordings'].values()), '| grasps without roll before seen:', sum(blind[rid]['blind'] for rid in grasps), '| leak check: none |', revision[:12])
