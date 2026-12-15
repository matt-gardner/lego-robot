"""Grow dynamic neighbourhoods (contact-graph BFS) around a creeping body; everything else frozen."""
import sys, time, json
sys.path.insert(0, '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests')
import numpy as np
from scenes import *
from frozen import neighbours


def contact_graph(st, gap=0.0003):
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    g = {b["id"]: set() for b in st["bodies"]}
    # overlaps at the recorded poses, plus every pair with cached manifold points after ONE native
    # step (the engine's own contact query incl. near/speculative contacts within its prediction gap)
    pairs = [(a, b) for a, b, _ in w.current_contacts()]
    w.step(1)
    pairs += [(a, b) for a, b, _ in w.solver_contact_methods()]
    for a, b in pairs:
        if a > 0 and b > 0:
            g[a].add(b); g[b].add(a)
    return g


def bfs(g, t, n):
    order, seen, q = [], {t}, [t]
    while q and len(order) < n:
        x = q.pop(0)
        for y in sorted(g[x]):
            if y not in seen:
                seen.add(y); order.append(y); q.append(y)
                if len(order) >= n:
                    break
    return order


if __name__ == "__main__":
    path, target = sys.argv[1], int(sys.argv[2])
    sizes = [int(x) for x in sys.argv[3].split(",")]
    secs = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
    st = load_state(path)
    g = contact_graph(st)
    print("degree", len(g[target]), sorted(g[target]))
    for n in sizes:
        dyn = bfs(g, target, n)
        sc, ids, frozen = extract(st, [target], radius=0.003, dynamic=dyn)
        # frozen = touching ring around the dynamic set
        ring = set()
        for d in [target] + dyn:
            ring |= g[d]
        ring -= set([target] + dyn)
        sc, ids, frozen = extract(st, [target], frozen=sorted(ring), dynamic=dyn)
        w = sc.build(); t0 = time.time()
        tr = Trace(w, int(secs / DT), every=25, overlap=False)
        i = ids[target]
        p = tr.P[:, i, :3]
        k1 = np.searchsorted(tr.t, 1.0)
        rate = np.linalg.norm(p[-1] - p[k1]) / (tr.t[-1] - tr.t[k1]) * 1e3
        others = max(tr.drift(ids[d], 1.0) for d in dyn) * 1e3 if dyn else 0
        print(f"n={n:3d} dyn={len(dyn)} frozen={len(frozen)} jump0-1s={np.linalg.norm(p[k1]-p[0])*1e3:.4f}mm "
              f"creep_rate(1s..)={rate:.4f}mm/s max_other_drift={others:.3f}mm wall={time.time()-t0:.1f}s", flush=True)
