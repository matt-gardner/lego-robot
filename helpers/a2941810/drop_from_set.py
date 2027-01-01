"""Leave some recordings out of a finished set, as a new revision of the same folder. usage: drop_from_set.py SET LIST.txt      LIST: trajectory ids, one per line"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-mask/src']
from so101.sft_view import SftView, current

store = Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1]
report = json.loads((store / 'sft/revisions' / current(store / 'sft') / 'collection.json').read_text())
out = {line.strip() for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()}
gone = {rid for rid, row in report['recordings'].items() if row['trajectory'].split('/')[1] in out}
names = {report['recordings'][rid]['trajectory'] for rid in gone}
for part in ('recordings', 'corrections', 'jumping_windows'):
    report[part] = {rid: value for rid, value in report[part].items() if rid not in gone}
report['segments'] = {key: spec for key, spec in report['segments'].items() if spec['trajectory'] not in names}
report['train_segments'] = sorted(report['segments'])
report['set_weights'] = {k: v for k, v in report.get('set_weights', {}).items() if k in {e.get('newest') for e in report['corrections'].values()}}
if 'FULL' in os.environ:  # Attempts or states from which a newest set, or a moment, gets its whole share.
    report['full_from'] = int(os.environ['FULL'])
report['summary'].update(train_segments=len(report['train_segments']), recordings=len(report['recordings']))
body = (json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + '\n').encode()
revision = hashlib.sha256(body).hexdigest()
folder = store / 'sft/revisions' / revision
folder.mkdir(parents=True)
(folder / 'collection.json').write_bytes(body)
SftView(folder)
(store / 'sft/CURRENT.json').write_text(json.dumps(dict(revision=revision)))
hashes = Counter(row['recording_sha256'] for row in report['recordings'].values())
print('left out', len(gone), 'of', len(out), 'listed | stay', len(report['recordings']), '| the same recording twice', sum(n > 1 for n in hashes.values()), '|', revision[:12])
print('commands', Counter(row['command'] for row in report['recordings'].values()))
print('kinds', Counter(str(e.get('newest', 'older')) for e in report['corrections'].values()))
print('close and lift', Counter(e['moment'] for e in report['corrections'].values()))
