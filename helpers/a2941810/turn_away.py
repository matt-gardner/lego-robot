"""16 plans from each start of the 106 where the hand is already turned well (planner turns < 10 degrees within 1.7 s), from the inputs the player saved. usage: turn_away.py OUT.json NAME=WEIGHTS...
Checks first that a saved plan comes out again with its own noise. One set of weights at a time; stops at rollouts_off."""
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np
import torch

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.off_path import robot_of
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
F, DRAWS, T = W / 'validation/r2-old', 16, {.5: 14, 1.: 29, 1.67: 49}
template = pickle.loads((W / 'panels/plans-EVALUATION-ONLY-far.pkl').read_bytes())[0]['sample']
OWN = '36dd29a9'
starts = {}
for r in map(json.loads, open(F / 'attempts.jsonl')):
    if r['start'] in starts or not r['late']:
        continue
    t = load_trajectory(ROOT / 'data/trajectories' / r['trajectory'])
    z = np.load(F / 'decisions' / f"{r['attempt']}.npz")
    robot, told = robot_of(t), np.asarray(t['requested_joint_targets_rad'])
    tick = r['outcome']['late_start']['tick']
    teacher, now = told[np.minimum(tick + np.rint(np.arange(1, 51) / 30 / .002).astype(int) - 1, len(told) - 1)], np.asarray(z['applied_before_rad'][0], float)
    if np.degrees(np.abs(teacher[:, 4] - now[4])).max() >= 10:
        continue
    sample = dict(template, images=z['images'][0], roles=[str(x) for x in z['roles'][0]], **{k: torch.from_numpy(np.asarray(z[k][0])) for k in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')})
    if 'task' in sample:
        sample['task'] = t.command.get('phrase', sample['task']) if isinstance(t.command, dict) else sample['task']
    starts[r['start']] = dict(sample=sample, seed=int(z['seed'][0]), plan=z['plan_rad'][0], now=now, teacher=teacher, limits=np.asarray(t.joint_limits), robot=robot, kind=r['kind'], pile=r['pile'])
rows = list(starts.values())
print(time.strftime('%T'), len(rows), 'starts, turned well', flush=True)
hands = lambda robot, q: np.array([robot.hand(q[i]) for i in T.values()]) * 1e3
out = Path(sys.argv[1])
found = json.loads(out.read_text()) if out.exists() else {}
for name, where in (part.split('=') for part in sys.argv[2:]):
    if name in found:
        continue
    loaded = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
    loaded[0].float().eval()
    policy = BatchPolicy(loaded, sizes=(16,))
    policy.targets = lambda chunk, previous, limits: decode_joints(decode_actions(chunk, encode_joints(previous, limits).astype(np.float32), loaded[2]), limits)  # All 50 rows.
    if name == 's670':
        chunk = policy.decide([x['sample'] for x in rows[:16]], [x['seed'] for x in rows[:16]])[0]
        worst = max(float(np.degrees(np.abs(policy.targets(c, x['now'], x['limits']) - x['plan'])).max()) for c, x in zip(chunk, rows))
        print('    the saved plans come out again, largest difference in degrees:', round(worst, 3), flush=True)
    turns, teach, off, high, joints = [], [], [], [], []
    for i, x in enumerate(rows):
        if (W / 'rollouts_off').exists():
            raise SystemExit('asked to stop')
        chunk = policy.decide([x['sample']] * DRAWS, [7000 + 100 * i + d for d in range(DRAWS)])[0]
        plans = np.array([policy.targets(c, x['now'], x['limits']) for c in chunk])
        turns.append([[np.degrees(p[k, 4] - x['now'][4]) for k in T.values()] for p in plans])
        teach.append([np.degrees(x['teacher'][k, 4] - x['now'][4]) for k in T.values()])
        d = np.array([hands(x['robot'], p) for p in plans]) - hands(x['robot'], x['teacher'])
        off.append(np.linalg.norm(d[..., :2], axis=-1)), high.append(d[..., 2])
        joints.append(np.degrees(np.abs(plans - x['teacher'])).mean((0, 1)))
    a, b, off, high = np.array(turns), np.array(teach)[:, None], np.array(off), np.array(high)
    e = a - b
    found[name] = dict(mean=e.mean((0, 1)).tolist(), spread=np.sqrt(a.var(1).mean(0)).tolist(), size=np.abs(e).mean((0, 1)).tolist(), over_10=(np.abs(e) > 10).mean((0, 1)).tolist(), flat=off.mean((0, 1)).tolist(), high=high.mean((0, 1)).tolist(), joints=np.mean(joints, 0).tolist())
    out.write_text(json.dumps(found, indent=1))
    np.savez(out.with_suffix(f'.{name}.npz'), turns=a, teacher=b)
    f = lambda key: '/'.join(f'{v:.1f}' for v in found[name][key])
    print(time.strftime('%T'), f'{name:8} after 0.5/1/1.67 s | turn beyond the planner: mean {f("mean")}, spread between draws of a state {f("spread")}, size {f("size")} deg, more than 10 deg off in {"/".join(f"{v:.0%}" for v in found[name]["over_10"])} | hand flat {f("flat")} mm, too high {f("high")} mm | by joint {f("joints")}', flush=True)
    del policy, loaded
    torch.mps.empty_cache()
