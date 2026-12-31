"""plates.py ENGINE [K=V ...]: a large baseplate laid from 1 mm onto one, two or four bricks, or another baseplate, slightly tilted: does it come to rest?"""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ.update(dict(x.split('=', 1) for x in sys.argv[2:])); sys.path[:0] = [sys.argv[1]]
from one_tick import SETTINGS
for k, v in SETTINGS.items(): os.environ.setdefault(k, v)
import legophys
from so101.pile_state import load_pile
D = Path('/mnt/dockyard/lego-robot-data/data/piles'); parts = {}
for n in ('pile_1526', 'pile_0322', 'pile_0584', 'pile_0159', 'pile_0113', 'pile_0265', 'pile_0119'):
    for b in load_pile(D / n).part_bytes: parts.setdefault(json.loads(b)['part_id'], b)
bricks = [p for p in ('3001', '3003', '3002', '3010', '3004') if p in parts]; brick = bricks[0]
print('brick', brick)
for plate in ('u8011', '397', '51595'):
    for name, places in dict(one=[(0, 0)], two=[(-40, 0), (40, 0)], four=[(-40, -25), (40, -25), (-40, 25), (40, 25)], plate=None).items():
        for tilt in (0., .3, 1.):
            w = legophys.World.from_catalog_part(parts[brick if places else plate].decode(), xyz=[*(np.array((places or [(0, 0)])[0]) * 1e-3), .0165 if places else .0], wxyz=[1., 0, 0, 0])
            for x, y in (places or [])[1:]: w.add_catalog_part(parts[brick].decode(), [x * 1e-3, y * 1e-3, .0165], [1., 0, 0, 0])
            w.step(300); top = max(np.asarray(w.poses())[:, 2])
            a = np.radians(tilt); w.add_catalog_part(parts[plate].decode(), [.003, .002, top + (.006 if places else .0045) + .064 * np.sin(a)], [np.cos(a / 2), 0, np.sin(a / 2), 0])
            w.step(1000); P = np.asarray(w.poses()); w.step(250); Q = np.asarray(w.poses()); over = min([c[2] for c in w.current_contacts()] or [0]) * 1e3
            print(f'{plate:6s} on {name:5s} tilt {tilt}: plate at {np.round(Q[-1][:3] * 1e3, 1)} moved in 0.5 s {np.linalg.norm(Q[:, :3] - P[:, :3], axis=1).max() * 1e6:8.1f} um, speed {np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max() * 1e3:7.3f} mm/s, deepest overlap {over:.3f} mm', flush=True)
