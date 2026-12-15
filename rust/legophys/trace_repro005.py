"""READ-ONLY trace of data repro-005 case CASE (0|1): per tick, the cold overlap
(current_contacts_with_methods) next to the solver rows the step used
(cached_pile_contact_geometry), plus body velocities.
usage: trace_repro005.py CASE TICKS EVERY"""
import hashlib, json, sys
from pathlib import Path
import legophys as l
rep = json.loads(Path('/mnt/dockyard/lego-robot-data/outputs/pile-f4-static-repro-005/repro.json').read_text())
case = rep['cases'][int(sys.argv[1])]
bodies = sorted(case['bodies'], key=lambda b: b['order'])
texts = [Path(b['manifest']).read_text() for b in bodies]
for b, t in zip(bodies, texts):
    assert hashlib.sha256(t.encode()).hexdigest() == b['manifest_sha256']
w = l.World.from_catalog_part(texts[0], xyz=bodies[0]['xyz'], wxyz=bodies[0]['wxyz'])
w.add_catalog_part(texts[1], bodies[1]['xyz'], bodies[1]['wxyz'])
print('parts', [b['part_id'] for b in bodies], 'shapes', [json.loads(t)['shapes'].__len__() for t in texts])
every = int(sys.argv[3])
for k in range(int(sys.argv[2])):
    w.step(1)
    if k % every:
        continue
    cold = [(a, b, round(g * 1e3, 4), m) for a, b, g, m in w.current_contacts_with_methods() if g < -2e-5]
    rows = w.cached_pile_contact_geometry()
    pair = [r for r in rows if sorted(r['pair']) == [1, 2]]
    deepest_row = min([r['signed_gap_m'] for r in pair], default=None)
    print(w.tick, 'cold', cold, '| pair rows', len(pair), 'eligible', sum(r['solver_eligible'] for r in pair),
          'deepest_row_mm', None if deepest_row is None else round(deepest_row * 1e3, 4),
          'sub', sorted({tuple(r['subshapes']) for r in pair})[:6], 'methods', w.solver_contact_methods(),
          'v', [[round(x * 1e3, 2) for x in v[:3]] for v in w.velocities()])
