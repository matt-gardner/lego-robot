"""Side-by-side for s203_wedge_partner_dynamic: Rapier variants (one ingredient at a
time) -> #21 and #9 max displacement over 2 s; optional contact dump for #9.
usage: rapier_sbs.py [dump]"""
import sys, json, subprocess
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
from frozen import load_state, extract
from scenes import contact_ring
HERE = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
BIN = '/workspace/target-oracle/release/fasttests-oracle-rapier'
st = load_state(f'{HERE}/states/s203_tick14000.json')
ring = contact_ring(st, [21, 9])
sc, ids, frozen = extract(st, [21], frozen=ring, dynamic=[9])
def run(steps=1000, fixed=(0,), dump=None, **kw):
    bodies = [{"manifest": json.loads(m), "xyz": x, "wxyz": q, "fixed": i in fixed} for i, (m, x, q) in enumerate(sc.items)]
    spec = {"dt": 0.002, "steps": steps, "record_every": 25, "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0},
            "bodies": bodies, **kw}
    if dump is not None:
        spec.update(dump_body=dump, dump_ticks=10)
    r = subprocess.run([BIN], input=json.dumps(spec), capture_output=True, text=True, check=True)
    fr = json.loads(r.stdout)['frames']
    R = np.array([[b[:3] for b in f['bodies']] for f in fr])
    d = {o: float(np.linalg.norm(R[:, ids[o]] - R[0, ids[o]], axis=1).max() * 1e3) for o in (21, 9)}
    return d, r.stderr
if len(sys.argv) > 1 and sys.argv[1] == 'dump':
    d, err = run(steps=10, dump=ids[9])
    for line in err.splitlines():
        if not line.startswith('{'): continue
        t = json.loads(line)
        rows = t['rows']
        by = {}
        for r in rows:
            by.setdefault(r['other'], []).append(r)
        print('tick', t['tick'], {o: [(len(v), v[0]['n_solver'], [round(x['dist'] * 1e6, 1) for x in v], [round(x['impulse'] * 1e6, 2) for x in v],
                                      [round(float(np.hypot(*x['tangent_impulse'])) * 1e6, 2) for x in v], [round(c, 3) for c in v[0]['normal']])] for o, v in by.items()})
    sys.exit()
for name, kw in [('default (fixed env, Simplified friction, 4 substeps)', {}),
                 ('env dynamic', {'fixed': ()}),
                 ('Coulomb per-point friction', {'friction_model': 'coulomb'}),
                 ('1 solver iteration', {'solver_iterations': 1}),
                 ('Coulomb + 1 iteration', {'friction_model': 'coulomb', 'solver_iterations': 1}),
                 ('no warm start', {'warmstart_coefficient': 0.0}),
                 ('Coulomb + 1 iter + env dynamic', {'friction_model': 'coulomb', 'solver_iterations': 1, 'fixed': ()})]:
    d, _ = run(**kw)
    print(f'{name:55s} #21 {d[21]:8.3f} mm   #9 {d[9]:8.3f} mm', flush=True)
