"""primitive after100 drop phase: per-chunk max body speed (wheel on PYTHONPATH). usage: prim_drop_speed.py [chunk=50]"""
import json, os, sys
import numpy as np
import legophys
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 50
root = os.path.abspath(os.path.join(FT, '..', '..', '..', 'outputs', 'solid_brick_v1', 'after-100'))
w = legophys.World.primitive_3001()
evs = [(round(500 * ev['simulation_time_s']), ev['placements']) for ev in json.load(open(os.path.join(root, 'drops.json')))['events']]
end = evs[-1][0] + 1300
t = 0; k = 0
while t < end:
    while k < len(evs) and evs[k][0] <= t:
        w.add_event(json.dumps(evs[k][1])); k += 1
    nxt = min([e[0] for e in evs[k:]] + [t + chunk, end])
    w.step(nxt - t); t = nxt
    v = np.asarray(w.velocities())
    if len(v):
        s = np.linalg.norm(v[:, :3], axis=1) * 1e3; wv = np.linalg.norm(v[:, 3:], axis=1)
        print(t, 'n', len(v), 'max v %.0f mm/s (#%d) max w %.1f (#%d)' % (s.max(), s.argmax() + 1, wv.max(), wv.argmax() + 1))
