"""The states in which the model itself was wrong (coordinator's loop, Dec 31), for WRONG in draws.py: mined hands (mined-mine-mine-stand-mass-N.json: wrong in at least 3 of 4 plans, against every accepted grasp)
and the answers to its own failed plays (rl-loop-stand-loop-N, rl-loop-push-loop-N, elsewhere-place-loop-N; all but the unselected ones of plays that succeeded).
usage: wrong_keys.py round-rlN   -> wrong-keys.json {set, keys: {command: {recording: [windows from the state on]}}}"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot

ROWS = 60  # Two seconds from the state on.
name = sys.argv[1]
lists = W / ('rl-' + name.removeprefix('round-'))
s = Snapshot(Path(os.environ['LEGO_ROOT']) / 'data/corrections' / name / 'sft')
R, wrong, source = s.view.report['recordings'], set(), {}
for f in W.glob('mined-mine-mine-stand-mass-[0-9]*.json'):
    for trajectory, row in json.loads(f.read_text()).items():
        if row['wrong'] >= .75:
            wrong.add(trajectory.split('/')[-1])
            source[trajectory.split('/')[-1]] = 'mined'
mass = set()  # All mass states are taught (262ce8a1, 16:5xZ: 86% of the unselected ones on never-taught crowded piles are wrong anyway); those known to be wrong count double.
for f in lists.glob('*stand-mass-[0-9]*.txt'):
    for line in f.read_text().splitlines():
        if line.strip():
            mass.add(line.strip().split('/')[-1])
for f in lists.glob('*rl-loop-stand-*.txt'), lists.glob('*push-loop-*.txt'), lists.glob('*place-loop-*.txt'), lists.glob('*wrong-piece-*.txt'):
    for g in f:
        for line in g.read_text().splitlines():
            if line.strip():
                wrong.add(line.strip().split('/')[-1])
                source[line.strip().split('/')[-1]] = 'own play'
fair = {line.strip().split('/')[-1] for pattern in ('other-commands/*-loop-*/fair.txt', 'results/*-loop-*/succeeded.txt') for f in P.glob(pattern) for line in f.read_text().splitlines() if line.strip()}  # Unselected moments of plays that succeeded: taught like any other, but not wrong.
wrong -= fair
keys, tally = {}, Counter()
for key, (_, _, segment, _, _) in s.data.items():
    rid = s.segments[segment][0]['recording_id']
    short = R[rid]['trajectory'].split('/')[-1]
    if rid in wrong or short in wrong or rid in mass or short in mass:
        keys.setdefault(R[rid]['command'], {}).setdefault(rid, []).append(key)
for command, own in keys.items():
    many = Counter()  # At most 12 of one pile (Matt's run of 16:24Z alone gave 49 places on pile_0228), the same ones each time.
    for rid in sorted(own, key=lambda rid: hashlib.sha256(rid.encode()).hexdigest()):
        pile = R[rid]['trajectory'].split('/')[0]
        many[pile] += 1
        if many[pile] > 12:
            del own[rid]
            tally['over 12 a pile, left to the usual draw'] += 1
            continue
        trajectory = s.view.trajectory(R[rid]['trajectory'])
        if 'succeeded' in str(trajectory.doc.get('correction', {}).get('play_moment', '')):
            del own[rid]
            tally['unselected, left out'] += 1
            continue
        own[rid] = sorted(own[rid], key=lambda key: int(key.rsplit(':', 1)[1]))[:ROWS]
        tally[command, source.get(rid) or source.get(R[rid]['trajectory'].split('/')[-1]) or 'mass, not known to be wrong'] += 1
double = [rid for own in keys.values() for rid in own if rid in wrong or R[rid]['trajectory'].split('/')[-1] in wrong]
part = W / 'wrong-keys.part'
part.write_text(json.dumps(dict(set=name, keys=keys, double=double)))
part.replace(W / 'wrong-keys.json')
print('WRONG', dict(tally), 'windows', sum(len(k) for own in keys.values() for k in own.values()), '| listed', len(wrong))
