"""Which scene a fresh sample belongs to and what counts in it: for push scenes that differ only in the goal (05e6eddd's groups.json). No model, CPU. As a module for fast_mix2.py."""
import hashlib
import json
from pathlib import Path

import numpy as np

held = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0


def scenes_of(files):
    """``{folder name of the recording: (scene, facts)}`` from groups.json files. A recording in several of them belongs to the largest group: a later list may complete an earlier scene, e.g. by a grasp."""
    found, size = {}, {}
    for file in files:
        for scene, group in json.loads(Path(file).read_text()).items():
            for name, facts in group['recordings'].items():
                key = name.split('/')[-1]
                if len(group['recordings']) > size.get(key, 0):
                    size[key], found[key] = len(group['recordings']), (f"{Path(file).parent.name} {scene}", dict(facts, source=Path(file).parent.name))
    return found


def rows_until_touch(facts, rows=50):
    """How many of the plan's rows lie before the first touch; without one, up to the landing; at least 1."""
    until = facts.get('touch_tick') if facts.get('touch_tick') is not None else facts.get('land_tick')
    return rows if until is None else int(np.clip(np.ceil((until - facts['decision_tick']) * .002 * 30), 1, rows))


def group(samples, where, weight=3.):
    """Samples at the decision by scene: ``(taught, asked)``, lists of scenes with two goals or more; asked ones lie on piles that are never taught."""
    by, there = {}, set()
    for x in samples:
        if x['at_decision'] and x['folder'] in where and x['folder'] not in there:  # Once, though it be in two sets.
            there.add(x['folder'])
            scene, facts = where[x['folder']]
            until = rows_until_touch(facts)
            by.setdefault(scene, []).append(dict(x, facts=facts, until=until, arm_weight=np.where((np.arange(50) < until) & (x['sample']['task'] == 'push'), weight, 1.).astype(np.float32)))  # A grasp from the same state has the ordinary weights.
    whole = [own for _, own in sorted(by.items()) if len(own) > 1]
    return [own for own in whole if not held(own[0]['pile'])], [own for own in whole if held(own[0]['pile'])]


def draw(scene, rng, most=3):
    """Up to three answers of a scene; where the commands differ, one of each comes first."""
    mixed, first = [scene[i] for i in rng.permutation(len(scene))], {}
    for x in mixed:
        first.setdefault(x['sample']['task'], x)
    own = list(first.values())
    return (own + [x for x in mixed if not any(x is y for y in own)])[:most]


def only_pushes(scenes):
    """The scenes with their pushes alone, those with two or more: the measure of where the hand lands is made for pushes."""
    return [own for own in ([x for x in scene if x['sample']['task'] == 'push'] for scene in scenes) if len(own) > 1]


def follows(places, right):
    """Does the planned place of the hand move with the goal as the planner's does? places, right: [answers of ONE scene, 2] in mm. For each pair whose right places lie 5 mm or more apart: the share of the right difference that is made, along it."""
    found = []
    for a in range(len(right)):
        for b in range(a):
            gap = right[a] - right[b]
            if np.linalg.norm(gap) >= 5:
                found.append(float(np.dot(places[a] - places[b], gap) / np.dot(gap, gap)))
    return found
