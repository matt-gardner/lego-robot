"""Made-up input for analyze.py, from real recordings: OLD repeats the recording with a little noise, NEW with more. Shows that the tables read the right things; says nothing about any weights."""
import json, os, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.trajectory_data import encode_joints, load_trajectory
W, R = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data/trajectories'
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(1)
members = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-1/training/validation_set.json').read_text())['members']
where = {}
for f in R.glob('pile_*/traj_*'):
    if f.parent.name in {m['id'].split('-')[0] for m in members}:
        where[load_trajectory(f).doc['recording_id']] = f
def chunk(t, tick):
    ticks = np.minimum(tick + np.round(np.arange(50) / 30 / .002).astype(int), len(t['requested_joint_targets_rad']) - 1)
    return encode_joints(t['requested_joint_targets_rad'][ticks], t.joint_limits)
windows, aims = [], []
for m in members:
    i = m['id'].split(':')[0]
    if i not in where: continue
    t = load_trajectory(where[i]); windows.append(dict(id=m['id'], recording=i, trajectory=str(where[i].relative_to(R)), command=t.command['phrase'], tick=m['tick'], pieces=len(t.parts), original=m['original'])); aims.append(chunk(t, m['tick']))
aims = np.array(aims); (out / 'windows.json').write_text(json.dumps(windows))
own = [r for r in json.loads((W / 'evaluation_rows.json').read_text()) if r['command'] == 'grasp'][:300]; states, limits, want = [], [], []
for r in own:
    t = load_trajectory(R / '../corrections/round-1-evaluation-starts/trajectories' / r['trajectory']); states.append(f"grasp/{r['state']}"); limits.append(np.asarray(t.joint_limits)); want.append(chunk(t, r['tick']))
want = np.array(want); (out / 'states.json').write_text(json.dumps(dict(states=states, moments=[r['moment'] for r in own], piles=[r['pile'] for r in own])))
(out / 'rendered.pkl').write_bytes(pickle.dumps(dict(limits=limits)))
mean = {s: want[[i for i, x in enumerate(states) if x == s]].mean(0) for s in set(states)}
for name, noise, share in (('old', 1., 0.), ('new', 2., .5)):
    np.savez(out / f'{name}.npz', windows_plans=aims + rng.normal(0, noise, (4, len(aims), 1, 6)), windows_wanted=aims, windows_loss=np.full((4, len(aims)), noise), states_wanted=want,
             states_plans=np.stack([np.array([mean[s] + share * (w - mean[s]) for s, w in zip(states, want)])] * 4))
print(len(windows), 'windows of', len(members), len(states), 'state targets')
