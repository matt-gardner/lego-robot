"""Starts for the weights of run k: first the late places in which weights-25 lifted the piece and the other late ones it played, with the same noise; then what is left of the 352."""
import json, shutil
from collections import Counter
from pathlib import Path
W, P = Path(__file__).parent, Path('/Users/matt/data/dockyard/lego-planner-takeover')
new = W / 'rollouts-k'; new.mkdir()
KEEP = ('command', 'kind', 'phase', 'start_s', 'recording_left_s', 'beside_mm', 'trajectory', 'recording_id', 'late', 'pieces', 'target')
played, first = set(), []
for d in ('attempts-2', 'attempts-3'):
    for line in open(P / d / 'attempts.jsonl'):
        r = json.loads(line); played.add(r['attempt'])
        lifted = ((r['outcome'] or {}).get('progress') or {}).get('most_lift_mm', 0) >= 10
        if r['command'] == 'place' and (lifted or r['kind'] != 'whole'):
            place = int(r['attempt'][1:4]); assert r['seed'] == 20000 + place  # The player takes the noise from the place number.
            first.append((not lifted, dict(name=f'k{place:03}a', place=place, compare=f"{d}/{r['attempt']}", **{k: r[k] for k in KEEP})))
played |= {json.loads(line)['attempt'] for line in open(W / 'rollouts-2/attempts.jsonl')}
first = [r for _, r in sorted(first, key=lambda x: x[0])]
refused = {l.split()[2] for l in open(W / 'rollouts-2.log') if 'has no start left' in l}
rest = [dict(r, name='k' + r['name'][1:]) for r in json.loads((W / 'rollouts-2/starts.json').read_text()) if r['name'] not in played and str(r['place']) not in refused]
rows = first + rest; assert len({r['place'] for r in rows}) == len(rows)
(new / 'starts.json').write_text(json.dumps(rows, indent=1))
for name in ('client.json', 'server.json'): shutil.copyfile(W / 'rollouts-2' / name, new / name)  # Same server: the numbers of its requests go on.
print(len(first), 'to compare,', len(rest), 'left of the 352', Counter((r['command'], r['kind']) for r in rest).most_common(), 'refused before', len(refused))
