"""same.py A.npz B.npz ... -- whether two press.py --save files are equal to the last bit; if not, from which sample on."""
import sys
import numpy as np
a, b = (np.load(f) for f in sys.argv[1:3])
for k in ('joints', 'poses', 'depth', 'forces'):
    if k in a and k in b and len(a[k]):
        x, y = a[k], b[k]
        if x.shape != y.shape: print(k, 'shapes', x.shape, y.shape); continue
        d = np.flatnonzero((x != y).reshape(len(x), -1).any(1))
        print(f"{k}: {'equal' if not len(d) else f'differ from sample {d[0]} of {len(x)}, at most {np.abs(x - y).max():.2e}'}", end='; ')
print(f"seconds {a['steps'].sum():.2f} -> {b['steps'].sum():.2f} ({a['steps'].sum() / b['steps'].sum():.2f}x)")
