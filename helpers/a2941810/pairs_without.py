"""Takes every pair with a recording of which nothing is taught (UNTAUGHT, 0 to 9999 s) out of pairs.json. usage: pairs_without.py round-rlN"""
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
import pairs

name = sys.argv[1]
out = {line.split()[0] for f in ('untaught-46.txt', 'untaught-shoulder.txt', 'untaught-sideways.txt') for line in (pairs.W / f).read_text().splitlines() if line.endswith(' 0 9999')}
s = Snapshot(Path(os.environ['LEGO_ROOT']) / 'data/corrections' / name / 'sft')
R = s.view.report['recordings']
bad = {key for key, (_, _, segment, _, _) in s.data.items() if R[s.segments[segment][0]['recording_id']]['trajectory'] in out}
before, after = pairs.read(name), {}
for state, own in before.items():
    own = [[one[0], *(k for k in one[1:] if k not in bad)] for one in own if one[0] not in bad]
    own = [one for one in own if len(one) > 1]
    if own:
        after[state] = own
part = pairs.W / 'pairs.part'
part.write_text(json.dumps(dict(set=name, pairs=after)))
part.replace(pairs.W / 'pairs.json')
print('recordings out', len(out), 'windows of them', len(bad), '| states', len(before), '->', len(after), 'near', sum(k.startswith('near:') for k in after), 'aside', sum('-aside-' in k for k in after), '| gone:', sorted(before.keys() - after.keys()))
