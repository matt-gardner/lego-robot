"""The ordinary view without some of its TRAINING recordings, in a store of its own; the shared store stays as it is.
usage: drop_ordinary.py LIST.txt STORE-NAME [--compare]      LIST: pile_NNNN/traj_<id> at the start of each line. STORE-NAME: a new folder below data/, 'sft-...'.
Held-out recordings, scaling and reserved piles stay exactly the same; a held-out or unknown name in the list ends it with nothing written.
The trainer's table is taken from the old one, except for the piles that lost a recording: recordings are only compared within a pile. --compare builds it whole too, and compares."""
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-mask/src')]
from so101.control_model.view_rows import VERSION, _build, view_table
from so101.sft_view import SftView, current, publish

t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:6.0f} s', *a, flush=True)
names = {line.split()[0] for line in Path(sys.argv[1]).read_text().splitlines() if line.strip() and not line.startswith('#')}
store, shared = ROOT / 'data' / sys.argv[2], ROOT / 'data/sft'
assert sys.argv[2].startswith('sft-') and '/' not in sys.argv[2] and not store.exists(), 'the store must be new'
old = SftView(shared / 'revisions' / current(shared))
report = copy.deepcopy(old.report)
del report['successful_episodes']
rows = {row['trajectory']: (rid, row) for rid, row in report['recordings'].items()}
held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
assert not names - set(rows), f'not in the view: {sorted(names - set(rows))[:5]}'
assert not names & held, f'held out, not removed: {sorted(names & held)[:5]}'
print('before', Counter(row['command'] for row in report['recordings'].values()), '| leaves', Counter(rows[n][1]['command'] for n in names))
for name in names:
    del report['recordings'][rows[name][0]]
report['segments'] = {key: spec for key, spec in report['segments'].items() if spec['trajectory'] not in names}
report['train_segments'] = [key for key in report['train_segments'] if key in report['segments']]
report['summary'].update(train_segments=len(report['train_segments']), recordings=len(report['recordings']))
store.mkdir()
view = publish(store, report)
say('published, every window start checked', view.revision)
for part in ('validation_segments', 'normalization', 'reserved_entries', 'validation_piles'):
    assert view.report.get(part) == old.report.get(part), part
assert view.held_digest == old.held_digest

before = json.loads((shared / 'indexes' / f'{old.revision}-v{VERSION}.json').read_bytes())
assert before['version'] == VERSION and before['revision'] == old.revision
piles = {name.split('/')[0] for name in names}
sha = {row['recording_sha256']: row['trajectory'].split('/')[0] for row in old.report['recordings'].values()}
pile_of = lambda row: next(p for text in row if isinstance(text, str) for p in [next((sha[s] for s in (text, text.split(':')[0]) if s in sha), text.split('/')[0])])
some = copy.copy(view)
some._open = type(view._open)()
segments = {key: spec for key, spec in view.report['segments'].items() if key.split('/')[0] in piles}
some.report = dict(view.report, segments=segments, train_segments=[key for key in view.report['train_segments'] if key in segments])
fresh = json.loads(json.dumps(_build(some)))
known = {pile_of(row) for row in before['joined']}
assert known <= set(sha.values()), 'the joined intervals name no pile'
table = dict(version=VERSION, revision=view.revision, segments={key: (fresh if key in segments else before)['segments'][key] for key in view.report['segments']},
             joined=[row for row in before['joined'] if pile_of(row) not in piles] + fresh['joined'])
folder = store / 'indexes'
folder.mkdir()
(folder / f'{view.revision}-v{VERSION}.json').write_text(json.dumps(table))
view_table(view)
say(len(segments), 'segments of', len(piles), 'piles built anew,', len(view.report['segments']), 'in all | joined', len(before['joined']), '->', len(table['joined']))
print('stay', Counter(row['command'] for row in view.report['recordings'].values()), '| held-out recordings', len(held), 'unchanged')
if '--compare' in sys.argv:
    whole = json.loads(json.dumps(_build(view)))
    order = lambda t: sorted(map(json.dumps, t['joined']))
    say('whole build: segments the same', whole['segments'] == json.loads(json.dumps(table))['segments'], '| joined the same', order(whole) == order(table))
