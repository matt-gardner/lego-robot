"""Probe one part through the general converter stages. Usage: probe_part.py PID"""
import sys, collections
import numpy as np
from pathlib import Path
from so101 import rust_catalog_general as G

pid = sys.argv[1]
SRC = G.Source(Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw'))
tris, prims, deps = SRC.flatten_with_cylinders(pid)
print('tris', len(tris), 'native prims', len(prims), collections.Counter(p['kind'] for p in prims))
print('axis_aligned', G.axis_aligned(tris))
n = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
n = n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
dirs = collections.Counter(tuple(np.round(v, 2)) for v in n)
print('normal dirs (top 15):', dirs.most_common(15))
print('deps', sorted(deps)[:40] if deps else deps)
ax = G.prism_axis(tris)
print('prism_axis', ax)
lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
print('bbox mm', np.round(lo*1e3 if hi.max() < 1 else lo, 2), np.round(hi*1e3 if hi.max() < 1 else hi, 2))
