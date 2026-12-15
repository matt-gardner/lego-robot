"""Locate fidelity failures for one part: worst source and shape samples (mm).
Usage: locate_fidelity.py PID [N]"""
import sys, os, collections
import numpy as np
import batch_general as B
from so101 import rust_catalog_general as G

pid = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
os.makedirs('/tmp/locate', exist_ok=True); B.init('/tmp/locate')
r = B.one({'part_id': pid}, 'rect'); sh = r.get('shapes') or []
print(pid, r['status'], r.get('body_method'), len(sh), collections.Counter(s['kind'] for s in sh))
full0, _, _ = B.SRC.flatten(pid, intercept=False)
d = G.fidelity(sh, full0, detail=n)
print('source points far from shapes (x,y,z,dist mm):')
for p in d['source_far']: print('  ', p)
print('shape points far from source:')
for p in d['shapes_far']: print('  ', p)
