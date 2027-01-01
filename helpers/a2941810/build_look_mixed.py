"""The audited ordinary set with look-first grasps in place of the old ones, as a store of its own; the audited set stays as it is.
usage: build_look_first.py REMAKE-FOLDER NAME [--check-only]      REMAKE-FOLDER: use.txt, use.json, replaced.txt; NAME: a new folder below data/, 'ordinary-...'

Makes data/NAME/{sft,trajectories,catalog}, the trainer's table (anew only for piles that changed) and W/blind-NAME/{ordinary,corrections,heldout}.json.
Held-out recordings, scaling and reserved piles stay exactly the same. A new grasp teaches no roll in windows that begin before its `seen`."""
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT, CODES, W = Path(os.environ['LEGO_ROOT']), Path(os.environ['CODES']), Path(__file__).parent
sys.path[:0] = [str(CODES / 'code-seen/src')]
from so101.control_model.view_rows import VERSION, _build, view_table
from so101.sft_view import SftView, continuous_ranges, current, policy_rows, publish, rows_digest, starts
from so101.trajectory_data import load_trajectory
from detours import without

t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:6.0f} s', *a, flush=True)
lines = lambda p: [line.split()[0] for line in p.read_text().splitlines() if line.strip() and not line.startswith('#')]
remake, home, shared = Path(sys.argv[1]), ROOT / 'data' / sys.argv[2], ROOT / 'data/sft-audited-20261226'
source = Path(os.environ['LEGO_PLANNER']) / 'corrections/grasp-look-first-20261227/trajectories'
assert sys.argv[2].startswith('ordinary-') and '/' not in sys.argv[2] and not home.exists(), 'the folder must be new'
old = SftView(shared / 'revisions' / current(shared))
report = copy.deepcopy(old.report)
del report['successful_episodes']
use, about, replaced = lines(remake / 'use.txt'), json.loads((remake / 'use.json').read_text()), set(lines(remake / 'replaced.txt'))
use, replaced = without(remake, use, about, replaced)
breaks = set(lines(remake.parent / 'side-rule/breaks-from-seen-look-first.txt')) & set(use)
use = [rid for rid in use if rid not in breaks]
replaced -= {about[rid]['old_id'] for rid in breaks}  # Their old versions stay whole, as for the detours.
print(len(breaks), 'look-first ones that take the larger turn left out; their old versions stay')
old_seen = json.loads((W / 'blind-real/ordinary.json').read_text())
rows = report['recordings']
held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
closed = {row['pile_sha256'] for row in report['reserved_entries']} | {row['pile_sha256'] for row in rows.values() if row['trajectory'] in held}
assert len(set(use)) == len(use) and set(use) <= set(about) and not set(use) & set(rows)
assert Counter(about[rid]['old_id'] for rid in use) == Counter(replaced), 'each replaced one needs exactly one new one'
assert replaced <= set(rows) and not {rows[rid]['trajectory'] for rid in replaced} & held and all(rows[rid]['command'] == 'grasp' for rid in replaced)

fresh_rows, fresh_segments, blind, windows = {}, {}, {}, Counter()
for rid in use:
    a = about[rid]
    trajectory = load_trajectory(source / a['trajectory']).validate()
    doc, before = trajectory.doc, rows[a['old_id']]
    assert doc['recording_id'] == rid and doc['success'] is True and not doc['sft_exclusion'] and trajectory.command['phrase'] == 'grasp', rid
    assert doc['pile_sha256'] == before['pile_sha256'] and doc['pile_sha256'] not in closed, rid
    assert load_trajectory(old.trajectories / before['trajectory']).command['target_index'] == trajectory.command['target_index'], rid
    made = {}
    for low, high in continuous_ranges(trajectory):
        part = policy_rows(trajectory, low, high)
        if offsets := starts(part):
            made[f"{a['trajectory']}/{low}-{high}"] = dict(trajectory=a['trajectory'], range=[low, high], offsets=offsets, rows_sha256=rows_digest(part))
            windows['before seen'] += sum(low + i < a['seen'] for i in offsets)
            windows['from seen on'] += sum(low + i >= a['seen'] for i in offsets)
    assert made, f'{rid}: no window'
    fresh_segments.update(made)
    fresh_rows[rid] = dict(command='grasp', group=f"seed_{doc['seed']}", trajectory=a['trajectory'], pile_sha256=doc['pile_sha256'], recording_sha256=doc['recording_sha256'], original_grade=None)
    blind[rid] = dict(blind=True, seen=a['seen'], start=a['start'], closes=a['closes'], turn=a['turn'], look_first=True)
say(len(use), 'new grasps opened, none held out or reserved | their windows', dict(windows))
if '--check-only' in sys.argv:
    raise SystemExit

gone = {rows[rid]['trajectory'] for rid in replaced}
lost = {key for key, spec in report['segments'].items() if spec['trajectory'] in gone}
print('before', Counter(row['command'] for row in rows.values()), '| windows of the replaced ones', sum(len(report['segments'][key]['offsets']) for key in lost))
# Of a replaced one stay the windows that begin with the piece in view and end their first 0.3 s before the jaws close: there it hardly turns any more.
rid_of, kept_windows, held_back = {rows[rid]['trajectory']: rid for rid in replaced}, 0, set()
for key in lost:
    spec = report['segments'][key]
    a = old_seen[rid_of[spec['trajectory']]]
    offsets = [] if a['seen'] is None or a['closes'] is None else [i for i in spec['offsets'] if a['seen'] <= spec['range'][0] + i <= a['closes'] - 9]
    kept_windows += len(offsets)
    if offsets:
        spec['offsets'] = offsets
    else:
        held_back.add(key)
stays = {report['segments'][key]['trajectory'] for key in lost - held_back}
replaced = {rid for rid in replaced if rows[rid]['trajectory'] not in stays}  # From here on: those with no window left.
lost = held_back
print('replaced ones that stay from first sight on:', len(stays), 'with', kept_windows, 'windows; without any window:', len(replaced))
report['recordings'] = {rid: row for rid, row in rows.items() if rid not in replaced} | fresh_rows
report['segments'] = {key: spec for key, spec in report['segments'].items() if key not in lost} | fresh_segments
report['train_segments'] = [key for key in report['train_segments'] if key not in lost] + list(fresh_segments)
loose = [row for row in report['prefix_audit'] if {row['parent'], row['child']} & replaced]  # Shared beginnings with a recording that is gone.
assert all(rows[row['parent']]['command'] != rows[row['child']]['command'] for row in loose), 'the same command: the trainer would have joined them'
report['prefix_audit'] = [row for row in report['prefix_audit'] if row not in loose]
print('shared beginnings that went with a replaced grasp, none ever joined:', loose)
report['summary'].update(train_segments=len(report['train_segments']), recordings=len(report['recordings']))
(home / 'sft').mkdir(parents=True)
(home / 'catalog').symlink_to('../catalog')
fresh_names = {row['trajectory'] for row in fresh_rows.values()}
for name in {row['trajectory'] for row in report['recordings'].values()}:
    link = home / 'trajectories' / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to((source if name in fresh_names else old.trajectories) / name)
view = publish(home / 'sft', report)
say('published, every window start checked', view.revision)
for part in ('validation_segments', 'normalization', 'reserved_entries', 'validation_piles'):
    assert view.report.get(part) == old.report.get(part), part
assert view.held_digest == old.held_digest

before = json.loads((shared / 'indexes' / f'{old.revision}-v{VERSION}.json').read_bytes())
assert before['version'] == VERSION and before['revision'] == old.revision
piles = {name.split('/')[0] for name in gone} | {row['trajectory'].split('/')[0] for row in fresh_rows.values()}
sha = {row['recording_sha256']: row['trajectory'].split('/')[0] for r in (old.report, view.report) for row in r['recordings'].values()}
pile_of = lambda row: next(p for text in row if isinstance(text, str) for p in [next((sha[s] for s in (text, text.split(':')[0]) if s in sha), text.split('/')[0])])
some = copy.copy(view)
some._open = type(view._open)()
segments = {key: spec for key, spec in view.report['segments'].items() if key.split('/')[0] in piles}
some.report = dict(view.report, segments=segments, train_segments=[key for key in view.report['train_segments'] if key in segments])
fresh = json.loads(json.dumps(_build(some)))
assert {pile_of(row) for row in before['joined']} <= set(sha.values())


def moved(entry):  # The table names each recording's folder; the kept ones lie below the new store now.
    return json.loads(json.dumps(entry).replace(str(old.trajectories) + '/', str(view.trajectories) + '/'))


table = dict(version=VERSION, revision=view.revision, segments={key: fresh['segments'][key] if key in segments else moved(before['segments'][key]) for key in view.report['segments']},
             joined=[row for row in before['joined'] if pile_of(row) not in piles] + fresh['joined'])
(home / 'sft/indexes').mkdir()
(home / 'sft/indexes' / f'{view.revision}-v{VERSION}.json').write_text(json.dumps(table))
view_table(view)
say(len(segments), 'segments of', len(piles), 'piles built anew,', len(view.report['segments']), 'in all | joined', len(before['joined']), '->', len(table['joined']))
print('stay', Counter(row['command'] for row in view.report['recordings'].values()), '| held-out recordings', len(held), 'unchanged')

lists = W / f'blind-{sys.argv[2]}'
lists.mkdir()
kept = {rid: row for rid, row in json.loads((W / 'blind-real/ordinary.json').read_text()).items() if rid not in replaced}
assert not set(kept) & set(blind)
for row in kept.values():  # Every window that begins before `seen` teaches no roll, however little the hand turns until then (coordinator, Dec 27, 10:17Z).
    row['blind'] = row['blind'] or row['seen'] is not None
(lists / 'ordinary.json').write_text(json.dumps(kept | blind))
(lists / 'heldout.json').write_bytes((W / 'blind-real/heldout.json').read_bytes())
corrections = json.loads((W / 'blind-round-4-B-look-first.json').read_text())
for row in corrections.values():
    row['blind'] = row['blind'] or row['seen'] is not None
(lists / 'corrections.json').write_text(json.dumps(corrections))
print('grasps without roll before seen: old ones', sum(row['blind'] for row in kept.values()), 'new ones', len(blind))
