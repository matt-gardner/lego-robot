"""How large would one scene holding every part of every training pile be? CPU only."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from so101.sft_view import SftView, current

data = Path(sys.argv[1])
view = SftView(data / 'sft/revisions' / current(data / 'sft'))
most, frames, walls = Counter(), {}, Counter()
piles = set()
for row in view.report['recordings'].values():
    t = view.trajectory(row['trajectory'])
    walls[len(t.static_boxes)] += 1
    piles.add(row['pile_sha256'])
    counts = Counter(p['part_id'] for p in t.parts)
    for name, n in counts.items():
        most[name] = max(most[name], n)
    for p in t.parts:
        frames.setdefault(p['part_id'], set()).add(str(p['frame']))
print('piles', len(piles), 'walls', dict(walls))
print('distinct parts', len(most), 'instances if each part has its largest count', sum(most.values()))
print('parts with several frames', {k: len(v) for k, v in frames.items() if len(v) > 1})
print('largest counts', most.most_common(12))
print('catalog dirs', [p.name for p in (data / 'catalog').resolve().iterdir()][:20])
