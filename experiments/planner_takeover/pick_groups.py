"""Which same-state groups to show. usage: pick_groups.py WORK ROUND [ROUND ...]

Only states a policy was in itself, with three or four pieces; at rest two, as the camera sees none of them there. Per kind
of moment the states are sorted by pile and the middle one is taken, or the next one if its pile is shown already. Measured
from the attempt's own piece: at rest = first decision of a whole attempt; approach = hand more than 30 mm above the grasp;
hovering = less than 30 mm above and at least 30 mm beside; close beside = less than 30 mm above and 10 to 30 mm beside. All
before any contact.
"""
import json
from pathlib import Path
import sys

found = {name: [] for name in ('at rest', 'approach', 'hovering', 'close beside')}
for part in sys.argv[2:]:
    for path in (Path(sys.argv[1]) / part / 'states').glob('*.json'):
        for state in json.loads(path.read_text()):
            good = [asked for asked in state.get('asked', ()) if 'saved' in asked]
            rest = state.get('start') == 'whole' and state.get('decision') == 0
            if len(good) < (2 if rest else 3) or state['stage'] != 'before contact':
                continue
            own = next(asked for asked in good if asked['target'] == state['own'])
            over, beside = own['over'] * 1e3, own['beside'] * 1e3
            kind = 'at rest' if rest else 'approach' if over > 30 else 'hovering' if beside >= 30 else 'close beside' if beside >= 10 else None
            if kind:
                found[kind].append((state['pile'], state['id'], round(over), round(beside), [asked['saved'] for asked in sorted(good, key=lambda asked: asked['target'] != state['own'])], [asked['pixels'] for asked in good]))
used = set()
for kind, states in found.items():
    states.sort()
    middle = len(states) // 2
    chosen = next(state for state in states[middle:] + states[:middle] if state[0] not in used)
    used.add(chosen[0])
    print(json.dumps(dict(kind=kind, of=len(states), pile=chosen[0], id=chosen[1], over_mm=chosen[2], beside_mm=chosen[3], pixels=chosen[5], recordings=chosen[4])))
