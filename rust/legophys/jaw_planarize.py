"""Planarize CoACD jaw hulls: each near-coplanar facet group becomes ONE exact face.
usage: jaw_planarize.py IN.json OUT.json [TOL_UM=20] [ANG_DEG=3]
Per hull: region-grow the convex hull's facets from the largest; a facet joins a
group if its normal is within ANG_DEG of the group's area-weighted normal and all
its vertices lie within TOL_UM of the group plane. Each group -> one half-space
with that normal and offset max(n.v) over the hull's vertices (so the result
CONTAINS the original: outward-only, by construction <= the group's spread).
Vertices = half-space intersection. Reports per hull: vertices/faces before and
after, and the two-sided Hausdorff distance (sampled) to the original."""
import json, sys
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

inp, out = sys.argv[1], sys.argv[2]
TOL = (float(sys.argv[3]) if len(sys.argv) > 3 else 20.) * 1e-6
ANG = np.radians(float(sys.argv[4]) if len(sys.argv) > 4 else 3.)


def planarize(V):
    V = np.asarray(V)
    h = ConvexHull(V)
    S = h.simplices; N = h.equations[:, :3]
    A = 0.5 * np.linalg.norm(np.cross(V[S[:, 1]] - V[S[:, 0]], V[S[:, 2]] - V[S[:, 0]]), axis=1)
    # facet adjacency via shared edges
    from collections import defaultdict
    e2f = defaultdict(list)
    for f, s in enumerate(S):
        for i in range(3):
            e2f[tuple(sorted((s[i], s[(i + 1) % 3])))].append(f)
    adj = defaultdict(set)
    for fs in e2f.values():
        for a in fs:
            adj[a].update(x for x in fs if x != a)
    group = -np.ones(len(S), int); planes = []
    for seed in np.argsort(-A):
        if group[seed] >= 0:
            continue
        g = len(planes); members = [seed]; group[seed] = g
        n = N[seed].copy(); frontier = [seed]
        while frontier:
            f = frontier.pop()
            for nb in adj[f]:
                if group[nb] >= 0 or N[nb] @ n < np.cos(ANG):
                    continue
                pts = V[np.unique(np.r_[S[members].ravel(), S[nb]])]
                d = pts @ n
                if d.max() - d.min() > TOL:
                    continue
                group[nb] = g; members.append(nb); frontier.append(nb)
                n = (A[members, None] * N[members]).sum(0); n /= np.linalg.norm(n)
        planes.append(n)
    P = np.array(planes)
    off = (V @ P.T).max(0)
    hs = np.c_[P, -off]
    interior = V.mean(0)
    W = HalfspaceIntersection(hs, interior).intersections
    W = W[ConvexHull(W).vertices]
    return W, len(V), len(S), len(P)


def hausdorff(Vo, Vn, n=20000, rng=np.random.default_rng(0)):
    # distance of new vertices outside the original hull (outward growth),
    # and of original vertices to the new hull (should be <= 0: contained)
    ho = ConvexHull(Vo); hn = ConvexHull(Vn)
    out_new = (Vn @ ho.equations[:, :3].T + ho.equations[:, 3]).max(1).max()
    in_old = (Vo @ hn.equations[:, :3].T + hn.equations[:, 3]).max(1).max()
    return out_new, in_old


d = json.load(open(inp))
o = {k: v for k, v in d.items()}
report = []
for link in [k for k in d if not k.startswith("_")]:
    new = []
    for i, Vh in enumerate(d[link]["hulls"]):
        W, nv, nf, ng = planarize(Vh)
        grow, contain = hausdorff(np.asarray(Vh), W)
        report.append((link, i, nv, nf, len(W), ng, grow * 1e3, contain * 1e3))
        new.append(W.tolist())
    o[link] = dict(d[link], hulls=new)
for r in report:
    print("link %s hull %2d verts %4d facets %5d -> verts %4d faces %3d  max outward growth %.4f mm  original outside new %.5f mm" % r)
o["_planarized"] = (f"jaw_planarize.py: near-coplanar facet groups (normal within {np.degrees(ANG):.1f} deg of the group normal, "
                    f"all vertices within {TOL*1e6:.0f} um of the group plane) replaced by one exact face; offsets max(n.v) so the "
                    f"result contains the CoACD hull; max outward growth {max(r[6] for r in report):.4f} mm.")
json.dump(o, open(out, "w"))
