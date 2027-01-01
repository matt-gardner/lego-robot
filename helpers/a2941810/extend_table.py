"""The row table of a set that was made from another by adding or leaving out recordings, in a minute instead of ten: what is the same in both is taken from the base's table.

Only segments the base does not have (same name, range, starts and digest of the rows) are read and checked, and shared intervals are compared again only on piles
whose recordings differ. The result is the table that so101.control_model.view_rows would build. Taken over means: the base's recordings are not opened again.

usage: extend_table.py SET BASE [--check]      names below data/corrections; --check compares with SET's existing full table and writes nothing"""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.sparse_windows import WindowIntervals
from so101.control_model.view_rows import FOCUS, VERSION
from so101.sft_view import SftView, current, starts
from so101.simulation_corpus import validate_clean_expert

D, began = Path(os.environ['LEGO_ROOT']) / 'data/corrections', time.time()
check = '--check' in sys.argv
new, base = (SftView(D / name / 'sft/revisions' / current(D / name / 'sft')) for name in sys.argv[1:3])
path_of = lambda view: view.root.parents[1] / 'indexes' / f'{view.revision}-v{VERSION}.json'
path, old = path_of(new), json.loads(path_of(base).read_bytes())
assert old['version'] == VERSION and old['revision'] == base.revision
assert check or not path.exists(), 'it has a table'
assert new.report['prefix_audit'] == base.report['prefix_audit'], 'other shared beginnings: build the whole table'

training, segments, frames, read = set(new.report['train_segments']), {}, {}, 0
base_training = set(base.report['train_segments'])
linked = {}


def same_file(name):
    """Both views open the very same recording under this name."""
    if name not in linked:
        linked[name] = (new.trajectories / name).resolve() == (base.trajectories / name).resolve()
    return linked[name]


for key, spec in new.report['segments'].items():
    before = base.report['segments'].get(key)
    if before == spec and (key in training) == (key in base_training) and same_file(spec['trajectory']):
        segments[key] = old['segments'][key]
    else:
        episode, rows = new.segment(key)
        validate_clean_expert(episode, rows)
        offsets = spec['offsets']
        if offsets != sorted(set(offsets)) or not set(offsets) <= set(starts(rows)):
            raise ValueError(f'ineligible window start: {key}')
        focus = FOCUS.get(episode['task'], ())
        del episode['dense_recording']
        segments[key] = dict(episode=episode, length=len(rows), entities=len(rows[0]['command_roles']), frames=[rows[i]['source_frame'] for i in offsets],
                             focus=[n for n, i in enumerate(offsets) if rows[i].get('phase') in focus])
        read += 1


def members(view):
    """The recordings with training windows, by pile."""
    found = defaultdict(set)
    for key in view.report['train_segments']:
        name = view.report['segments'][key]['trajectory']
        if view.report['segments'][key]['offsets']:
            found[name.split('/')[0]].add(name)
    return found


now, was = members(new), members(base)
changed = {pile for pile, own in now.items() if own != was.get(pile) or not all(map(same_file, own))}
joined = [row for row in old['joined'] if row[0].split('/')[0] in now and row[0].split('/')[0] not in changed]
windows = {}
for key in training:
    name = new.report['segments'][key]['trajectory']
    if name.split('/')[0] in changed:
        windows.update({f"{segments[key]['episode']['recording_sha256']}:{frame}": (name, frame) for frame in segments[key]['frames']})
joined += [[*a, *b] for a, b in WindowIntervals(new, windows).parent.items()]
table = json.loads(json.dumps(dict(version=VERSION, revision=new.revision, segments=segments, joined=joined)))
print(f'{len(segments)} segments, {read} read anew; {len(changed)} of {len(now)} piles compared again; {time.time() - began:.0f} s')
if check:
    full = json.loads(path.read_bytes())
    order = lambda rows: sorted(map(tuple, rows))
    print('segments the same:', full['segments'] == table['segments'], '| shared intervals the same:', order(full['joined']) == order(table['joined']), len(joined))
    raise SystemExit(full['segments'] != table['segments'] or order(full['joined']) != order(table['joined']))
path.parent.mkdir(exist_ok=True)
descriptor, name = tempfile.mkstemp(dir=path.parent)
with os.fdopen(descriptor, 'w') as stream:
    json.dump(table, stream)
os.chmod(name, 0o644)
os.replace(name, path)
