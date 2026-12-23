"""Triangle and geometry counts for the training scenes. CPU only."""
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from so101.live_dense_photo import PROFILES, _Library
from so101.dense_planar_print import SUPPORTED
from so101.sft_view import SftView, current

data = Path(sys.argv[1])
view = SftView(data / 'sft/revisions' / current(data / 'sft'))
source = data / 'catalog/source'
with np.load(PROFILES / 'dense_arm_visual_v1.npz') as rig:
    meta = json.loads(rig['meta'].item())
    print('robot', Counter(g['kind'] for g in meta['geoms']), 'triangles', sum(len(rig[f"f{g['id']}"]) for g in meta['geoms'] if g['kind'] == 'mesh'))
    print([(g['id'], g['kind'], g['link'], g.get('size'), [round(c, 3) for c in g['color'][:3]]) for g in meta['geoms']])
rows = {r['pile_sha256']: r for r in view.report['recordings'].values()}
totals, printed = [], 0
with zipfile.ZipFile(source / 'complete.zip') as archive:
    library = _Library(archive, source)
    for row in list(rows.values())[:25]:
        t = view.trajectory(row['trajectory'])
        printed += any(p['part_id'] in SUPPORTED for p in t.parts)
        totals.append(sum(len(library.part(p['part_id'], p['frame'])[0]) for p in t.parts if p['part_id'] not in SUPPORTED))
print('triangles per pile min/median/max', min(totals), np.median(totals), max(totals), 'piles with printed parts', printed, 'of', len(totals))
print(t.static_boxes)
