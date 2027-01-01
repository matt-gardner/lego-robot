"""Does the planned roll follow the picture or the arm's own history? Neighbouring decisions of one attempt, the picture and box of one with the past of the other. usage: swap_test.py NAME=WEIGHTS [DRAWS=8]       GPU, ~1 min."""
import sys

import numpy as np

label, weights = sys.argv[1].split('=')
draws = int(sys.argv[2]) if len(sys.argv) > 2 else 8
sys.argv = ['closing_check.py', 'play']
import closing_check as c
from so101.trajectory_data import decode_actions, decode_joints, encode_joints

loaded = c.load_entity_checkpoint(c.ROOT / 'outputs' / weights, 'mps')
loaded[0].float().eval()
policy, by = c.BatchPolicy(loaded, sizes=(c.SIZE,)), {(s['run'], s['attempt'], s['decision']): s for s in c.states}
import json
rows = json.loads((c.P / 'results/r1-compare/near-right-swap-pairs.json').read_text())
rows = rows.get('pairs', rows) if isinstance(rows, dict) else rows
pairs = [(by[r['run'], r['attempt'], int(r['a'])], by[r['run'], r['attempt'], int(r['b'])]) for r in rows]
PAST = 'history_state', 'history_action'
mix = lambda look, past, box=None: dict(sample=dict(look['sample'], **{k: past['sample'][k] for k in PAST}, entity_box=(box or look)['sample']['entity_box'], entity_visibility=(box or look)['sample']['entity_visibility']), applied=past['applied'], trajectory=past['trajectory'])
mixed = [x for a, b in pairs for x in (mix(a, a), mix(b, b), mix(a, b), mix(b, a), mix(b, a, a), mix(a, b, b))]  # own a, own b, (1) picture+box a past b, (2) picture+box b past a, (3) only the picture of b in a, only the picture of a in b
N, SIX = len(mixed), 6
plans = []
for d in range(draws):
    found = []
    for i in range(0, N, c.SIZE):
        some = mixed[i:i + c.SIZE]
        chunks, _ = policy.decide([s['sample'] for s in some], [(7919 * ((i + k) // SIX) + 1000003 * d) & 0x7fffffff for k in range(len(some))])  # The six of a pair share their noise.
        for s, chunk in zip(some, chunks, strict=True):
            limits = c.limits[s['trajectory']] if c.limits[s['trajectory']] is not None else c.common
            found.append(decode_joints(decode_actions(chunk, encode_joints(s['applied'], limits).astype(np.float32), loaded[2]), limits))
    plans.append(found)
plans = np.array(plans)
roll = np.median(np.degrees(plans[:, :, -1, 4] - np.array([s['applied'][4] for s in mixed])), 0).reshape(-1, SIX)
np.savez_compressed(c.W / f'swap-{label}.npz', plans=plans.reshape(draws, -1, SIX, 50, 6), middles=roll, attempt=[a['attempt'] for a, _ in pairs])
gap = roll[:, 1] - roll[:, 0]
attempts = np.array([a['attempt'] for a, _ in pairs])
near = abs(gap) >= 5
def verdict(one, two, text):  # how far the swap carries it to the other's plan
    share = np.stack(((roll[:, one] - roll[:, 0]) / gap, (roll[:, two] - roll[:, 1]) / -gap), 1)
    middle = {x: float(np.median(share[(attempts == x) & near])) for x in sorted(set(attempts[near]))}
    v = np.array(list(middle.values()))
    print(f'{label} {text}: share {np.median(v):.2f}, over 0.5 in {(v > .5).sum()} of {len(v)} attempts |', v.round(2).tolist())
print(len(pairs), 'pairs,', near.sum(), 'still 5 deg apart with this noise')
verdict(2, 3, 'the past swapped')
verdict(4, 5, 'only the picture swapped')
