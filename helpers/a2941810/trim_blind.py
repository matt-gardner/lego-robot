"""Two views without the windows of grasps that begin before the piece is seen, where the hand turns blindly. The recordings stay, with their later windows.
usage: trim_blind.py ordinary|corrections FRAMES.json NEW-NAME      FRAMES: {recording id: {"blind": bool, "seen": frame or null}}, see frames_of()
Held-out recordings, scaling and reserved piles stay the same. A recording that keeps no window leaves the view. Nothing existing is changed."""
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-seen/src')]
from so101.sft_view import SftView, current, publish


def frames_of(path):
    """``{recording id: first frame a window may begin at}``; None: no window of it is good. Only blind ones are named."""
    data = json.loads(Path(path).read_text())
    rows = data.get('recordings', data)
    return {rid: row['closes'] if row['seen'] is None else row['seen'] for rid, row in rows.items() if row['blind']}  # Never seen before the jaws close: from the closing on.


kind, first, name = sys.argv[1], frames_of(sys.argv[2]), sys.argv[3]
assert '/' not in name
if kind == 'ordinary':
    old_store, store = Path((Path(__file__).parent / 'ordinary-store').read_text().strip()), ROOT / 'data' / name
    assert name.startswith('sft-')
else:
    base, home = ROOT / 'data/corrections/all-corrections-1', ROOT / 'data/corrections' / name
    old_store, store = base / 'sft', home / 'sft'
assert not store.exists(), 'the store must be new'
old = SftView(old_store / 'revisions' / current(old_store))
report = copy.deepcopy(old.report)
report.pop('successful_episodes', None)
by_name = {row['trajectory']: rid for rid, row in report['recordings'].items()}
held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
unknown = set(first) - set(report['recordings'])
assert not unknown, f'not in the view: {sorted(unknown)[:3]}'
assert not {report['recordings'][rid]['trajectory'] for rid in first} & held, 'a held-out recording is named'
assert all(report['recordings'][rid]['command'] == 'grasp' for rid in first)
count, before = lambda: Counter({c: sum(len(s['offsets']) for s in report['segments'].values() if s['trajectory'] not in held and report['recordings'][by_name[s['trajectory']]]['command'] == c) for c in ('grasp', 'place', 'push', 'view')}), None
before = count()
kept, touched = {}, set()
for key, spec in report['segments'].items():
    rid = by_name[spec['trajectory']]
    if rid in first:
        seen = first[rid]
        offsets = [] if seen is None else [i for i in spec['offsets'] if spec['range'][0] + i >= seen]
        if len(offsets) != len(spec['offsets']):
            touched.add(spec['trajectory'])
        if not offsets:
            continue
        spec = dict(spec, offsets=offsets)
    kept[key] = spec
report['segments'] = kept
left = {spec['trajectory'] for spec in kept.values()}
gone = {rid for rid, row in report['recordings'].items() if row['trajectory'] not in left}
for part in ('recordings', 'corrections', 'jumping_windows'):
    if part in report:
        report[part] = {rid: value for rid, value in report[part].items() if rid not in gone}
report['train_segments'] = [key for key in report['train_segments'] if key in kept]
report['summary'].update(train_segments=len(report['train_segments']), recordings=len(report['recordings']))
if kind == 'corrections':
    names = {e.get('newest') for e in report['corrections'].values()}
    report['set_weights'] = {k: v for k, v in report.get('set_weights', {}).items() if k in names}
    entries = report['corrections']
    home.mkdir(parents=True)
    (home / 'trajectories').symlink_to(base / 'trajectories')
    low = {}
    for spec in kept.values():
        rid = by_name[spec['trajectory']]
        low[rid] = min(low.get(rid, 1 << 30), spec['range'][0] + min(spec['offsets']))
    grasps = [rid for rid in entries if report['recordings'][rid]['command'] == 'grasp']
    print('grasp corrections that still begin at the decision:', sum(low[r] <= entries[r]['decision_frame'] for r in grasps), 'of', len(grasps))
after = count()
store.mkdir(parents=True)
view = publish(store, report)
for part in ('validation_segments', 'normalization', 'reserved_entries', 'validation_piles'):
    assert view.report.get(part) == old.report.get(part), part
assert view.held_digest == old.held_digest
print(kind, view.revision, '| blind', len(first), '| trimmed', len(touched), '| recordings that left', len(gone), '| recordings', dict(Counter(row['command'] for row in view.report['recordings'].values())))
print('training windows before', dict(before), 'after', dict(after), 'left of grasps', round(after['grasp'] / before['grasp'], 3))
