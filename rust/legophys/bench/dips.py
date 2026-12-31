"""dips.py ENGINE [K=V ...]: the two states a few ticks before a piece dips into the table: how deep it goes, tick by tick."""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ.update(dict(x.split('=', 1) for x in sys.argv[2:])); sys.path[:0] = [sys.argv[1]]
from one_tick import SETTINGS
for k, v in SETTINGS.items(): os.environ.setdefault(k, v)
import legophys
R = Path('/mnt/data/lego-planner-takeover/results/slow-contact')
for name, body in (('dip-0179', 17), ('dip-0308', 51), ('dip-0179-fall-r65', 1)):
    w = legophys.World.restore((R / f'{name}.state').read_bytes()); deep = []
    for _ in range(40):
        w.step(1); deep.append(min([c[2] for c in w.current_contacts() if c[0] == 0 and c[1] == body and c[2] > -.02] or [0.]) * 1e3)
    print(sys.argv[1].split('/')[-1], name, 'piece', body, 'deepest %.2f mm' % min(deep), 'first ticks', np.round(deep[:12], 2).tolist())
