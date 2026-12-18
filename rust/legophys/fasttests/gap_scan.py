"""Independent exact-geometry gap scan around one body vs the engine's rows (coordinator: separate skin-gap settling
from missing rows). Leaves: box, cylinder, annular_tube, convex_hull; table = z plane (lp_scene.TABLE_Z) and static
boxes. Signed distance by exact SDFs (hull: max over face planes, exact inside / face regions). Surfaces of both bodies
are sampled (spacing SP_MM, default 0.2 mm, edges included); a pair's gap = min over samples of the other leaf's SDF.
Compared with the engine's solver rows for BODY at tick 1 (cached_pile_contact_geometry).
usage: python gap_scan.py STATE.json BODY [RADIUS_MM=3]"""
import itertools, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_scene import Scene, TABLE_Z, quat_rot
from frozen import apply_static_boxes

st = json.load(open(sys.argv[1])); B = int(sys.argv[2])
RAD = float(sys.argv[3]) * 1e-3 if len(sys.argv) > 3 else 3e-3
SP = float(os.environ.get("SP_MM", "0.2")) * 1e-3
mans = [json.load(open(x["manifest_path"])) for x in st["bodies"]]
P = [np.asarray(x["pose_xyz_wxyz"], float) for x in st["bodies"]]


def hull_planes(V):
    V = np.asarray(V); c = V.mean(0); pl = []
    for i, j, k in itertools.combinations(range(len(V)), 3):
        n = np.cross(V[j] - V[i], V[k] - V[i]); L = np.linalg.norm(n)
        if L < 1e-12:
            continue
        n /= L; d = n @ V[i]
        if n @ c > d:
            n, d = -n, -d
        if np.all(V @ n <= d + 1e-9) and not any(np.allclose(n, q[0], atol=1e-6) and abs(d - q[1]) < 1e-9 for q in pl):
            pl.append((n, d))
    return pl


def leaves(b):
    """World-frame leaves of 1-based body b: (kind, R, t, shape, extra)."""
    out = []
    Rb = np.asarray(quat_rot(P[b - 1][3:])); tb = P[b - 1][:3]
    for s in mans[b - 1]["shapes"]:
        R = Rb @ np.asarray(quat_rot(s["pose"]["quat"])); t = tb + Rb @ np.asarray(s["pose"]["xyz"])
        out.append((s["kind"], R, t, s, hull_planes(s["vertices_m"]) if s["kind"] == "convex_hull" else None))
    return out


def sdf(leaf, X):
    kind, R, t, s, pl = leaf
    q = (X - t) @ R
    if kind == "box":
        d = np.abs(q) - np.asarray(s["half_extents_m"])
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    if kind in ("cylinder", "annular_tube"):
        r = np.hypot(q[:, 0], q[:, 1]); hz = np.abs(q[:, 2]) - s["half_length_m"]
        if kind == "cylinder":
            dr = r - s["radius_m"]
        else:
            ro, ri = s["outer_radius_m"], s["inner_radius_m"]; dr = np.abs(r - (ro + ri) / 2) - (ro - ri) / 2
        d = np.stack([dr, hz], 1)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    if kind == "convex_hull":
        return np.max(np.stack([q @ n - d for n, d in pl], 1), axis=1)
    return np.full(len(X), np.inf)


def grid(a, b):
    n = max(2, int(math.ceil(abs(b - a) / SP)) + 1); return np.linspace(a, b, n)


def samples(leaf):
    kind, R, t, s, pl = leaf; chunks = []
    if kind == "box":
        h = np.asarray(s["half_extents_m"])
        for ax in range(3):
            u, v = [i for i in range(3) if i != ax]
            A, Bg = np.meshgrid(grid(-h[u], h[u]), grid(-h[v], h[v]), indexing="ij")
            for sg in (-1, 1):
                p = np.zeros((A.size, 3)); p[:, ax] = sg * h[ax]; p[:, u] = A.ravel(); p[:, v] = Bg.ravel(); chunks.append(p)
    elif kind in ("cylinder", "annular_tube"):
        radii = [s["radius_m"]] if kind == "cylinder" else [s["outer_radius_m"], s["inner_radius_m"]]
        hl = s["half_length_m"]; ro = max(radii); ri = 0.0 if kind == "cylinder" else s["inner_radius_m"]
        th = np.linspace(0, 2 * math.pi, max(16, int(2 * math.pi * ro / SP)), endpoint=False)
        for r in radii:
            T, Z = np.meshgrid(th, grid(-hl, hl), indexing="ij")
            chunks.append(np.stack([r * np.cos(T.ravel()), r * np.sin(T.ravel()), Z.ravel()], 1))
        T, Rr = np.meshgrid(th, grid(ri, ro), indexing="ij")
        for z in (-hl, hl):
            chunks.append(np.stack([Rr.ravel() * np.cos(T.ravel()), Rr.ravel() * np.sin(T.ravel()), np.full(T.size, z)], 1))
    elif kind == "convex_hull":
        V = np.asarray(s["vertices_m"]); rng = np.random.default_rng(0)
        for n, d in pl:
            F = V[np.abs(V @ n - d) < 1e-9]
            if len(F) < 3:
                continue
            ext = np.ptp(F, axis=0); m = int(min(4000, max(50, np.prod(np.sort(ext)[1:]) / SP ** 2)))
            chunks.append(rng.dirichlet(np.ones(len(F)), size=m) @ F); chunks.append(F)
            for i, j in itertools.combinations(range(len(F)), 2):   # edges (incl. diagonals; harmless)
                k = int(np.linalg.norm(F[j] - F[i]) / SP) + 2
                chunks.append(F[i] + np.outer(np.linspace(0, 1, k), F[j] - F[i]))
    if not chunks:
        return np.zeros((0, 3))
    return np.vstack(chunks) @ R.T + t


LB = leaves(B); SB = [samples(l) for l in LB]
allB = np.vstack([x for x in SB if len(x)])
cB = P[B - 1][:3]; rB = np.linalg.norm(allB - cB, axis=1).max()
res = {}
# table plane and static boxes
res[0] = float((allB[:, 2] - TABLE_Z).min())
for k, bx in enumerate(st.get("static_boxes") or []):
    lf = ("box", np.asarray(quat_rot(bx["wxyz"])), np.asarray(bx["center_m"]), {"half_extents_m": bx["half_m"]}, None)
    res[1_000_000 + k] = float(sdf(lf, allB).min())
for o in range(1, len(P) + 1):
    if o == B or np.linalg.norm(P[o - 1][:3] - cB) > rB + 0.05:   # coarse cull before sampling
        continue
    LO = leaves(o); SO = [samples(l) for l in LO]
    allO = np.vstack([x for x in SO if len(x)]); del SO
    allO = allO[np.linalg.norm(allO - cB, axis=1) <= rB + RAD]
    if not len(allO):
        continue
    cO = allO.mean(0); rO = np.linalg.norm(allO - cO, axis=1).max()
    nearB = allB[np.linalg.norm(allB - cO, axis=1) <= rO + RAD]
    g = min([float(sdf(lo, nearB).min()) for lo in LO] if len(nearB) else [np.inf])
    g = min(g, min(float(sdf(lb, allO).min()) for lb in LB))
    res[o] = g

sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); apply_static_boxes(w, st); w.step(1)
rows = {}; rowpts = {}
for r in w.cached_pile_contact_geometry():
    if B in r["pair"] and r["solver_eligible"]:
        o = r["pair"][0] if r["pair"][1] == B else r["pair"][1]
        rows.setdefault(o, []).append(round(r["signed_gap_m"] * 1e6, 1))
        c2 = r["pair"][1]; Pw = np.asarray(w.poses())[c2 - 1]
        rowpts.setdefault(o, []).append(np.asarray(quat_rot(Pw[3:7])) @ np.asarray(r["point_body2_m"]) + Pw[:3])
print("body", B, mans[B - 1]["part_id"], "spacing_mm", SP * 1e3)
for o, g in sorted(res.items(), key=lambda kv: kv[1]):
    if g > RAD:
        continue
    nm = "table" if o == 0 else ("static%d" % (o - 1_000_000) if o >= 1_000_000 else mans[o - 1]["part_id"])
    flag = "MISSING_ROWS" if g <= 5e-6 and o not in rows else ""
    print("pair %-7s %-12s exact_gap_um %9.1f  engine_rows %s %s" % (o, nm, g * 1e6, rows.get(o, []), flag))
for o in rows:
    if o not in res:
        print("pair %-7s engine rows only (not in scan radius): %s" % (o, rows[o]))

# Within-pair manifold completeness (coordinator): PATCH_WITH=o [PATCH_UM=10]. True patch = surface samples of
# either body within PATCH_UM of the other body; compare its in-plane extent (PCA) and hull area with the rows'.
if os.environ.get("PATCH_WITH"):
    o = int(os.environ["PATCH_WITH"]); tol = float(os.environ.get("PATCH_UM", "10")) * 1e-6
    LO = leaves(o); allO = np.vstack([x for x in (samples(l) for l in LO) if len(x)])
    dB = np.min(np.stack([sdf(lo, allB) for lo in LO], 1), axis=1)
    dO = np.min(np.stack([sdf(lb, allO) for lb in LB], 1), axis=1)
    patch = np.vstack([allB[dB <= tol], allO[dO <= tol]])
    R_ = np.asarray(rowpts.get(o, []))
    print("PATCH pair", B, o, "tol_um", tol * 1e6, "patch_pts", len(patch), "rows", len(R_))
    if len(patch) >= 3:
        c = patch.mean(0); U, S, Vt = np.linalg.svd(patch - c, full_matrices=False)
        nrm = Vt[2]; ax = Vt[:2]

        def stats(X):
            Q = (X - c) @ ax.T
            ext = Q.max(0) - Q.min(0)
            try:
                from scipy.spatial import ConvexHull
                area = ConvexHull(Q).volume if len(Q) >= 3 and np.linalg.matrix_rank(Q - Q.mean(0)) == 2 else 0.0
            except Exception:
                area = float("nan")
            return ext, area, Q
        ep, ap, Qp = stats(patch)
        print("  patch normal", np.round(nrm, 3), "extent_mm", np.round(ep * 1e3, 3), "hull_area_mm2", round(ap * 1e6, 4))
        if len(R_):
            er, ar, Qr = stats(R_)
            print("  rows  extent_mm", np.round(er * 1e3, 3), "hull_area_mm2", round(ar * 1e6, 4),
                  "row in-plane pts mm", np.round(Qr * 1e3, 3).tolist())
            print("  row/patch extent ratio", np.round(er / np.maximum(ep, 1e-12), 3), "area ratio", round(ar / ap, 3) if ap else None)
