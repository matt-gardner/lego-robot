"""Find published parts whose native clip planes change under the corrected
outward-orientation rule (commit 4c8cac5). Compares every clipped native shape
from flatten_with_cylinders in each published manifest with a fresh run.
Usage: audit_clip_flip.py OUT.json"""
import json, glob, sys
import numpy as np
from pathlib import Path
from so101 import rust_catalog_general as G

OUT = Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277')
SRC = G.Source(Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw'))


def key(cl):
    return tuple(np.round(list(cl['normal'])+[cl['offset_m']], 7))


pub = {}   # pid -> {version: manifest path}
for v in sorted(glob.glob(str(OUT/'list-v*.json'))):
    d = json.load(open(v))
    for p in d['parts']:
        pub.setdefault(p['part_id'], {})[Path(v).stem] = p['manifest']

res = {}
for pid, vers in sorted(pub.items()):
    clipped = {}
    for ver, mp in vers.items():
        m = json.load(open(mp))
        cs = [s for s in m['shapes'] if s.get('end_clip_planes')]
        if cs:
            clipped[ver] = (mp, cs)
    if not clipped:
        continue
    _, prims, _ = SRC.flatten_with_cylinders(pid)
    fresh = {(round(float(np.asarray(s['pose']['xyz'])[0]), 7), round(float(np.asarray(s['pose']['xyz'])[1]), 7), round(float(np.asarray(s['pose']['xyz'])[2]), 7)):
             sorted(key(c) for c in s.get('end_clip_planes', [])) for s in prims if s.get('end_clip_planes')}
    bad = {}; matched = 0
    for ver, (mp, cs) in clipped.items():
        for s in cs:
            k = tuple(round(float(x), 7) for x in s['pose']['xyz'])
            if k not in fresh:
                continue   # section-derived clip (different code path, unaffected)
            matched += 1
            if fresh[k] != sorted(key(c) for c in s['end_clip_planes']):
                bad[ver] = mp
                break
    if not matched:
        continue
    res[pid] = {'versions_with_clipped_natives': sorted(clipped), 'affected_versions': bad}
    print(pid, 'AFFECTED' if bad else 'ok', sorted(bad), flush=True)

aff = sorted(p for p, r in res.items() if r['affected_versions'])
json.dump({'checked_parts_with_clipped_natives': len(res), 'affected': aff, 'detail': res}, open(sys.argv[1], 'w'), indent=1)
print('checked', len(res), 'affected', len(aff), aff)
