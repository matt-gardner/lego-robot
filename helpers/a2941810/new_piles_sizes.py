"""How often a very large plate lies in new staged piles and in old ones of the same piece count (40+). No renderer. Also: does every staged pile load."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def main():
    from so101.arm_planner import surface_points
    from so101.pile_state import load_pile
    data = Path(os.environ['LEGO_ROOT']) / 'data'
    os.environ['LEGO_PILE_CATALOG_STORE'] = str((data / 'catalog').resolve() / 'rust-pile-catalogs')
    size = {}

    def largest(pile):
        for name, raw in zip(pile.ids if hasattr(pile, 'ids') else [p['part_id'] for p in pile.parts], pile.part_bytes):
            if name not in size:
                size[name] = float(np.ptp(np.asarray(surface_points(raw)), axis=0).max()) * 1e3
            yield size[name]
    new = sorted((Path(os.environ['LEGO_PLANNER']) / 'new-piles/staged').glob('pile_*'))
    old = [p.parent for p in sorted((data / 'piles').glob('pile_*/pile.json'))]
    old = [p for p in old if len(json.loads((p / 'pile.json').read_bytes())['plan']) >= 40]
    old = [old[i] for i in np.random.default_rng(0).permutation(len(old))[:200]]
    for name, group in (('new', new), ('old', old)):
        top = np.array([max(largest(load_pile(p))) for p in group])
        print(name, len(group), 'all load; piles with a piece longer than 150 mm', round(100 * (top > 150).mean()), '%, 200 mm', round(100 * (top > 200).mean()), '%')
    print('staged ones the one-in-five rule keeps out of lessons:', [p.name for p in new if int(hashlib.sha256(p.name.encode()).hexdigest(), 16) % 5 == 0])


if __name__ == '__main__':
    main()
