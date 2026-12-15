"""Scan: which LDraw primitives each catalog part uses, and leftover raw faces."""
import json, sys, collections
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces')
LD = ROOT/'source/ldraw'
files = {str(p.relative_to(LD)).lower(): p for p in LD.rglob('*.dat')}


def resolve(name):
    name = name.replace('\\', '/').lower()
    for c in ('parts/'+name, 'p/'+name, name):
        if c in files:
            return c
    return None


cache = {}


def walk(key, stack=()):
    """Return (Counter of p/ primitive refs at first p/ level, raw face count in parts/ files)."""
    if key in cache:
        return cache[key]
    prims, raw = collections.Counter(), 0
    if key in stack:
        return prims, raw
    for line in files[key].read_text(errors='replace').splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == '1' and len(f) >= 15:
            child = resolve(' '.join(f[14:]))
            if child is None:
                prims['MISSING'] += 1
            elif child.startswith('p/'):
                prims[child[2:]] += 1
            else:
                p, r = walk(child, stack+(key,))
                prims.update(p); raw += r
        elif f[0] in ('3', '4'):
            raw += 1
    cache[key] = (prims, raw)
    return cache[key]


entries = json.loads((ROOT/'catalog.json').read_text())['parts']
total = collections.Counter(); parts_using = collections.Counter(); raw_hist = []
for e in entries:
    k = resolve(e['part_id']+'.dat')
    if k is None:
        continue
    p, r = walk(k)
    for name in p:
        parts_using[name] += 1
    total.update(p); raw_hist.append(r)
raw_hist = np.array(raw_hist)
print('parts', len(raw_hist), 'raw faces median', np.median(raw_hist), 'p90', np.percentile(raw_hist, 90), 'zero raw', int((raw_hist == 0).sum()))
for name, n in parts_using.most_common(60):
    print(f'{n:6d} parts  {total[name]:7d} refs  {name}')
