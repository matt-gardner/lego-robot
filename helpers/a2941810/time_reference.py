"""Reference times from the learner's own function on real recordings, against the server's judge (recorded targets on mac-1). CPU only."""
import glob, json, collections, numpy as np, sys
from pathlib import Path
from so101.policy_trial import DT, recorded_success_tick, start_tick
from so101.trajectory_data import load_trajectory
import os; D = Path(os.environ['LEGO_ROOT']); E = D/'data/collection-logs/episode-tests'
real = collections.defaultdict(set)
for f in glob.glob(str(E/'mac-1/episodes-*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r.get('success') and r['start'].startswith('s'): real[r['late_start']['offset_s']].add(round(r['episode_s'], 3))
print('real judge, by offset', {k: sorted(v) for k, v in real.items()})
v = json.loads((D/'data/sft/revisions'/json.loads((D/'data/sft/CURRENT.json').read_text())['revision']/'collection.json').read_bytes()); held = {v['segments'][k]['trajectory'] for k in v['validation_segments']}
names = sorted(r['trajectory'] for r in v['recordings'].values() if r['command'] == 'grasp' and r['trajectory'] not in held)
found, bad, small = collections.defaultdict(list), [], 0
for n in names:
    t = load_trajectory(D/'data/trajectories'/n)
    if len(t.parts) >= 40 or not (t.doc.get('engine') or {}).get('settings'): continue
    small += 1
    try: end = recorded_success_tick(t)
    except ValueError as e: bad.append((n, str(e))); continue
    for o in (0., -2., -2.25):
        try: found[o].append((end - start_tick(t, 'close', o)) * DT)
        except ValueError: pass
print(small, 'small training grasps, without a reference', len(bad), bad[:3])
for o, x in found.items(): print('offset', o, 'from poses: min, 5%, median, 95%, max', np.percentile(x, [0, 5, 50, 95, 100]).round(2).tolist())
