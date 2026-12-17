"""Which round LDraw primitive families do failing parts use? Samples failing parts
from a converter rows file, walks their subfile references recursively and
counts primitive families per part. Usage: round_feature_census.py ROWS N"""
import json, re, sys, collections
from pathlib import Path
import numpy as np

LD = Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw')
FAM = [('sphere', r'sphe'), ('cone', r'con\d'), ('torus', r'^(?:48/)?\d+-\d+t(?:o|i|or)'), ('cyl_sloped', r'cyls'),
       ('cyl', r'cyl[io]?\.dat|cyli|cylo'), ('disc', r'disc|ndis'), ('chord', r'chrd'), ('ring', r'ring')]
cache = {}


def resolve(name):
    name = name.replace('\\', '/').lower()
    for d in ('parts', 'p', 'parts/s'):
        p = LD/d/name
        if p.exists():
            return p, d
    return None, None


def prims(name, depth=0):
    if name in cache:
        return cache[name]
    p, d = resolve(name)
    out = collections.Counter()
    if p is None or depth > 12:
        return out
    if d == 'p':
        out[name.lower()] += 1
    for l in p.read_text(errors='ignore').splitlines():
        if l.startswith('1 '):
            out.update(prims(l.split()[-1], depth+1))
    cache[name] = out
    return out


rows = [json.loads(l) for l in open(sys.argv[1])]
fails = [r for r in rows if r['status'] in ('needs_curved_body', 'deviates')]
rng = np.random.default_rng(0)
pick = [fails[i] for i in rng.choice(len(fails), min(int(sys.argv[2]), len(fails)), replace=False)]
per_part = collections.Counter(); only = collections.Counter()
for r in pick:
    used = prims(r['part_id']+'.dat')
    fams = set()
    for n in used:
        base = n.split('/')[-1]
        for f, rx in FAM:
            if re.search(rx, base):
                fams.add(f); break
    for f in fams:
        per_part[f] += 1
    only[tuple(sorted(fams & {'sphere', 'cone', 'torus', 'cyl_sloped'}))] += 1
print('sampled', len(pick))
print('parts using family:', per_part.most_common())
print('combos of hard families:', only.most_common(12))
