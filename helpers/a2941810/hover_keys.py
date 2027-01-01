"""The beginnings (first 12 pictures) of the corrections made from hands that hover at the piece (21f1f7ff, rl-loop-stand-*): put into stand-keys.json as 'hover', for draws.py. After stand_moves.py. usage: hover_keys.py round-rlN"""
import json, os, sys
from pathlib import Path
W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
s, stand = Snapshot(Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1] / 'sft'), json.loads((W / 'stand-keys.json').read_text())
assert stand['set'] == sys.argv[1]
own = {line.strip() for f in Path('rl-' + sys.argv[1].removeprefix('round-')).glob('*rl-loop-stand-*.txt') for line in f.read_text().splitlines() if line.strip()}
keys = {}
for key, (_, _, segment, _, _) in s.data.items():
    if (rid := s.segments[segment][0]['recording_id']) in own:
        keys.setdefault(rid, []).append(key)
stand['hover'] = {rid: sorted(k, key=lambda x: int(x.rsplit(':', 1)[1]))[:12] for rid, k in keys.items()}
assert len(keys) == len(own), (len(keys), len(own))
R, folder = s.view.report['recordings'], Path('rl-' + sys.argv[1].removeprefix('round-'))
away = {line.strip().split('/')[-1] for f in folder.glob('*commands_elsewhere-*.txt') for line in f.read_text().splitlines() if line.strip()}
stand['elsewhere'] = {'grasp': {}, 'place': {}}  # Robot moved, any start pose, open table (Dec 31): for ELSEWHERE_GRASP and ELSEWHERE_PLACE, windows of any moment.
for key, (_, _, segment, _, _) in s.data.items():
    rid = s.segments[segment][0]['recording_id']
    if (rid in away or R[rid]['trajectory'].split('/')[-1] in away) and R[rid]['command'] in stand['elsewhere']:
        stand['elsewhere'][R[rid]['command']].setdefault(rid, []).append(key)
found = sum(map(len, stand['elsewhere'].values()))
print('HOVER: of the elsewhere lists not in the set', len(away) - found)
assert len(away) - found <= .4 * len(away), (found, len(away), 'elsewhere')  # Refused ones (Dec 31: 94 without a name of the weights).
print('HOVER, ELSEWHERE', {c: (len(own), 'recordings', sum(map(len, own.values())), 'windows') for c, own in stand['elsewhere'].items()})
part = W / 'stand-keys.part'; part.write_text(json.dumps(stand)); part.replace(W / 'stand-keys.json')
print('HOVER', len(keys), 'corrections', sum(map(len, stand['hover'].values())), 'windows')
