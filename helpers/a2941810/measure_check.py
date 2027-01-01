"""Does the measure work, and how large is the wanted turn in the numbers the model learns? CPU, no weights. usage: measure_check.py"""
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']
import numpy as np

from so101.same_state import compare_turns

W = Path(__file__).parent
norm = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-2-same-model/training/metadata.json').read_text())['normalization']
JOINTS = ('pan', 'lift', 'elbow', 'wrist flex', 'wrist roll', 'gripper')
print('spread used for scaling, per joint', dict(zip(JOINTS, np.round(norm['action_std'], 1))))
for name in ('training', 'validation'):
    p = pickle.loads((W / f'panels/{name}.pkl').read_bytes())
    actions = np.array([np.asarray(s['actions'])[..., :6] for s in p.samples])
    hands, ways = p.hands(actions, norm)
    print(f'--- {name}: {len(set(p.states))} scenes, {len(p.states)} examples')
    print("  the planner's own answers through the same code:", compare_turns(p.states, ways, ways)['follows'])
    rng = np.random.default_rng(0)
    groups = defaultdict(list)
    [groups[s].append(i) for i, s in enumerate(p.states)]
    half = ways.copy()
    for own in groups.values():
        half[own] = ways[own[0]] + .5 * ((ways[own] - ways[own[0]] + 90) % 180 - 90)
    print('  answers that turn half as far:', compare_turns(p.states, half, ways)['follows'])
    lies = [abs((ways[a, 2] - ways[b, 2] + 90) % 180 - 90) for own in groups.values() for a, b in combinations(own, 2)]
    print('  wanted turn between two lies of a scene, degrees: median', round(float(np.median(lies)), 1))
    same_picture = same_box = pairs = 0
    apart = []
    for own in groups.values():
        mean = actions[own].mean(0)
        apart.append(((actions[own] - mean) ** 2).mean(0))
        for a, b in combinations(own, 2):
            pairs += 1
            same_picture += np.array_equal(p.samples[a]['images'], p.samples[b]['images'])
            same_box += np.array_equal(p.samples[a]['entity_box'], p.samples[b]['entity_box'])
    print(f'  pairs with the same picture {same_picture}, with the same box {same_box}, of {pairs}')
    apart = np.mean(apart, 0)  # [step, joint]: what an answer that ignores the lie loses, in the squared units of the loss.
    print('  loss that ignoring the lie costs, per joint, mean over the chunk', dict(zip(JOINTS, np.round(apart.mean(0), 4))), '| all joints', round(float(apart.mean()), 4))
    print('  by time 0-0.5 s / 0.5-1 / 1-1.7 s, wrist roll', [round(float(apart[a:b, 4].mean()), 4) for a, b in ((0, 15), (15, 30), (30, 50))], '| all joints', [round(float(apart[a:b].mean()), 4) for a, b in ((0, 15), (15, 30), (30, 50))])
