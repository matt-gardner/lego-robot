"""Per-stage pair trace (diag wheel) for a harvested scene's target and one partner.
usage: harv_diag.py STATE_SUBSTR TARGET PARTNER TICKS  (env knobs pass through; prints DIAGPAIR to stderr)"""
import json, os, sys
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
from frozen import load_state, extract
tag, tgt, partner, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
spec = [s for s in json.load(open(os.path.join(FT, 'harvested.json'))) if tag in s['state'] and s['target'] == tgt][0]
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [tgt], frozen=spec['frozen'], dynamic=spec['dynamic'])
a, b = sorted([ids[tgt] + 1, ids[partner] + 1]) if partner in ids else (0, ids[tgt] + 1)
os.environ['LEGOPHYS_DIAG_PAIR'] = f'{a},{b}'
print('pair', a, b, file=sys.stderr)
w = sc.build()
for t in range(1, T + 1):
    print(f'DIAGPAIR ======== TICK {t}', file=sys.stderr, flush=True)
    w.step(1)
