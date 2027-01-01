"""Is a large wrong turn random or systematic? The 157 states planned with several noises. usage: many_noise.py NAME=WEIGHTS [DRAWS=8]      GPU, ~1 min.      -> W/many-noise-NAME.npz (plans [draw, state, 50, 6] in radians)"""
import json, os, sys
from pathlib import Path
import numpy as np
label, weights = sys.argv[1].split('='); draws = int(sys.argv[2]) if len(sys.argv) > 2 else 8
sys.argv = ['closing_check.py', 'play']
import closing_check as c
from so101.trajectory_data import decode_actions, decode_joints, encode_joints
loaded = c.load_entity_checkpoint(c.ROOT / 'outputs' / weights, 'mps'); loaded[0].float().eval(); policy, out = c.BatchPolicy(loaded, sizes=(c.SIZE,)), []
for d in range(draws):
    plans = []
    for i in range(0, len(c.states), c.SIZE):
        some = c.states[i:i + c.SIZE]
        chunks, _ = policy.decide([s['sample'] for s in some], [(s['seed'] + 1000003 * d) & 0x7fffffff for s in some])
        for s, chunk in zip(some, chunks, strict=True):
            limits = c.limits[s['trajectory']] if c.limits[s['trajectory']] is not None else c.common
            plans.append(decode_joints(decode_actions(chunk, encode_joints(s['applied'], limits).astype(np.float32), loaded[2]), limits))
    out.append(plans)
out = np.array(out); need = {(r['run'], r['attempt'], int(r['decision'])): r['need_from_order_deg'] for r in json.loads((c.P / 'results/r1-compare/near-right-need.json').read_text())}
want = np.array([need[s['run'], s['attempt'], s['decision']] for s in c.states]); roll = np.degrees(out[:, :, -1, 4] - np.array([s['applied'][4] for s in c.states]))
np.savez_compressed(c.W / f'many-noise-{label}.npz', plans=out, run=[s['run'] for s in c.states], attempt=[s['attempt'] for s in c.states], decision=[s['decision'] for s in c.states], applied=[s['applied'] for s in c.states], need=want)
m = np.median(roll, 0); f = lambda x: np.dot(x, want) / np.dot(want, want)
print(f'{label}: spread between noises {np.median(roll.std(0)):.1f} deg (middle), {np.percentile(roll.std(0), 90):.1f} (90%) | single plans: slope {np.mean([f(x) for x in roll]):.2f}, left {np.mean(abs(want - roll)):.1f} | median of {draws}: slope {f(m):.2f}, left {np.mean(abs(want - m)):.1f}, wrong way over 10 deg {((abs(m) > 10) & (np.sign(m) != np.sign(want))).sum()}')
one = [i for i, s in enumerate(c.states) if s['attempt'] == 'e1798399501-0-410097']
for i in one: print('  decision', c.states[i]['decision'], 'needs', round(want[i], 1), 'planned', roll[:, i].round(0).astype(int).tolist())
