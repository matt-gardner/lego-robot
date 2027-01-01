"""Do the lies of one turned scene really reach the model as different inputs, and do its plans differ at all? CPU only."""
from itertools import combinations
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-turned/src', '/Users/matt/lego-robot-turned/scripts']
import numpy as np

W = Path(__file__).parent
panel = pickle.loads((W / 'turned/panel.pkl').read_bytes())
S, states = panel.samples, panel.states
pairs = [(a, b) for a, b in combinations(range(len(S)), 2) if states[a] == states[b]]
print(len(S), 'examples', len(pairs), 'pairs of lies; keys', {k: tuple(np.shape(v)) for k, v in S[0].items() if hasattr(v, 'shape')})
q = lambda v: np.percentile(v, [0, 10, 50, 90, 100]).round(4).tolist()
f = lambda s, k: np.asarray(s[k]).astype(float)
print('roles', S[0]['roles'])
print('INPUT between two lies of one scene (least, 10%, middle, 90%, most)')
print('  picture, share of pixels that differ at all   ', q([(np.abs(f(S[a], 'images') - f(S[b], 'images')).max(-1 if f(S[a], 'images').shape[-1] == 3 else -3) > 0).mean() for a, b in pairs]))
print('  picture, share of pixels differing by over 20 ', q([(np.abs(f(S[a], 'images') - f(S[b], 'images')).max(-1 if f(S[a], 'images').shape[-1] == 3 else -3) > 20).mean() for a, b in pairs]))
for k in ('history_state', 'history_action', 'entity_visibility'):
    print(f'  {k}: largest difference', q([np.abs(f(S[a], k) - f(S[b], k)).max() for a, b in pairs]))
mine = [[r == 'object' for r in s['roles']].index(True) for s in S]
print('  box of the told piece: largest difference     ', q([np.abs(f(S[a], 'entity_box')[mine[a]] - f(S[b], 'entity_box')[mine[b]]).max() for a, b in pairs]))
print('    its centre                                  ', q([np.abs(f(S[a], 'entity_box')[mine[a]][:3] - f(S[b], 'entity_box')[mine[b]][:3]).max() for a, b in pairs]))
print('    its shape numbers                           ', q([np.abs(f(S[a], 'entity_box')[mine[a]][3:] - f(S[b], 'entity_box')[mine[b]][3:]).max() for a, b in pairs]))
seen = np.array([f(S[i], 'entity_visibility').ravel()[mine[i]] for i in range(len(S))])
print('  told piece in the picture (visibility > 0):', int((seen > 0).sum()), 'of', len(S), '; pairs with identical pictures:', sum(np.array_equal(S[a]['images'], S[b]['images']) for a, b in pairs))
turn = lambda a, b: np.abs((a - b + 90) % 180 - 90)
some = [(a, b) for a, b in combinations(range(len(S)), 2) if states[a] != states[b]]
for n in ('r1', 'r2s670', 'r2s1000'):
    d = np.load(W / f'turned/{n}.npz')
    P, Q = d['plans'], d['wanted']
    print(n, 'OUTPUT difference between two lies, degrees; 0.5, 1, 1.7 s')
    for m in range(3):
        v = np.array([turn(P[a, m], P[b, m]) for a, b in pairs])
        print('   same scene: middle', np.median(v).round(3), '90%', np.percentile(v, 90).round(2), 'most', v.max().round(1), 'exactly 0:', int((v == 0).sum()), '| planner', np.median([turn(Q[a, m], Q[b, m]) for a, b in pairs]).round(1), '| other scene: middle', np.median([turn(P[a, m], P[b, m]) for a, b in some]).round(1))
        visible = [i for i, (a, b) in enumerate(pairs) if seen[a] > 0 and seen[b] > 0]
        if m == 2 and visible:
            print('   only where the piece is in both pictures:', len(visible), 'pairs, middle', np.median(v[visible]).round(3), '90%', np.percentile(v[visible], 90).round(2))
