"""Static-pose producer-depth fuzz: engine solver-row depth per leaf pair vs an independent sampled-solid oracle.
Two catalog parts A (plate/tile/brick) and B (part with tube/cap/stud features), A posed at random near a random
B leaf (no dynamics: rows of tick 1 are built from the initial poses). Oracle: max point depth of samples (interior,
faces, corners, rims, hull vertices) of each leaf inside the other leaf's solid (box, cylinder, annular tube, hull).
Flags a leaf pair whose deepest row exceeds the oracle by > TOL mm (over), or whose oracle depth exceeds every row
by > TOL (under).
usage: fz.py N SEED OUT.jsonl"""
import glob, json, sys
import numpy as np
import legophys
from scipy.spatial import ConvexHull

N, SEED, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
TOL = 0.1
rng = np.random.default_rng(SEED)
PIECES = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26"
import os
PP = os.environ.get("FZ_PARTPATHS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "partpaths.json"))
if not os.path.exists(PP):
    _p = {}
    for f in sorted(glob.glob(f"{PIECES}/batch_*/seed_*/pieces/*.json")):
        _p.setdefault(os.path.basename(f)[:-5], f)
    json.dump(_p, open(PP, "w"))
PATHS = json.load(open(PP))
def find(pid):
    return PATHS[pid]
A_IDS = os.environ.get("FZ_A", "3069bpc0,3068bp81,3004p0b,3666,3010py9,3070bpc3,87079p0k").split(",")
B_IDS = os.environ.get("FZ_B", "3029,48288p02,3009,87079p0k,30586,3298p17,3004p0b,4345bp03,2572").split(",")
WALL = os.environ.get("FZ_WALL") == "1"
TXT = {p: open(find(p)).read() for p in set(A_IDS + B_IDS)}
MAN = {p: json.loads(t) for p, t in TXT.items()}

def R(q):
    a, b, c, d = q
    return np.array([[1-2*(c*c+d*d), 2*(b*c-d*a), 2*(b*d+c*a)], [2*(b*c+d*a), 1-2*(b*b+d*d), 2*(c*d-b*a)], [2*(b*d-c*a), 2*(c*d+b*a), 1-2*(b*b+c*c)]])
def leaf_T(s):
    p = s["pose"]; return R(p["quat"]), np.array(p["xyz"], float)
def local_samples(s, n=3000):
    p = local_samples_raw(s, n)
    c = None if p is None else clip_keep(s, p)
    return p if c is None else p[c >= 0]
def local_samples_raw(s, n=3000):
    k = s["kind"]
    if k == "box":
        h = np.array(s["half_extents_m"], float)
        corners = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float) * h
        f = rng.uniform(-1, 1, (n, 3)); ax = rng.integers(3, size=n); f[np.arange(n), ax] = np.sign(f[np.arange(n), ax])
        return np.r_[rng.uniform(-1, 1, (n, 3)) * h, f * h, corners]
    if k in ("cylinder", "annular_tube"):
        ro = s.get("outer_radius_m", s.get("radius_m")); ri = s.get("inner_radius_m", 0.0); hl = s["half_length_m"]
        th = rng.uniform(0, 2 * np.pi, n); rho = np.sqrt(rng.uniform(ri ** 2, ro ** 2, n))
        inner = np.c_[rho * np.cos(th), rho * np.sin(th), rng.uniform(-hl, hl, n)]
        t2 = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        rims = [np.c_[r * np.cos(t2), r * np.sin(t2), np.full(96, z)] for r in ([ro, ri] if ri > 0 else [ro]) for z in (-hl, 0, hl)]
        return np.r_[inner, np.concatenate(rims)]
    if "vertices_m" in s:
        V = np.array(s["vertices_m"], float)
        return np.r_[rng.dirichlet(np.ones(len(V)), n) @ V, V]
    return None
def clip_keep(s, q):
    """end_clip_planes: outward BODY-frame normals (catalog.rs), material where n.p_body <= offset. q is leaf-local."""
    cl = s.get("end_clip_planes") or []
    if not cl: return None
    Rl, tl = leaf_T(s); pb = q @ Rl.T + tl
    return np.min([c["offset_m"] - pb @ np.array(c["normal"], float) for c in cl], axis=0)
def depth_in(s, q):
    d = depth_in_raw(s, q)
    c = clip_keep(s, q)
    return d if c is None else np.minimum(d, c)
def depth_in_raw(s, q):
    k = s["kind"]
    if k == "box":
        h = np.array(s["half_extents_m"], float); return (h - np.abs(q)).min(1)
    if k in ("cylinder", "annular_tube"):
        ro = s.get("outer_radius_m", s.get("radius_m")); ri = s.get("inner_radius_m", 0.0); hl = s["half_length_m"]
        rho = np.hypot(q[:, 0], q[:, 1])
        d = np.minimum(ro - rho, hl - np.abs(q[:, 2]))
        return np.minimum(d, rho - ri) if ri > 0 else d
    if "vertices_m" in s:
        if "_eq" not in s:
            s["_eq"] = ConvexHull(np.array(s["vertices_m"], float)).equations
        eq = s["_eq"]
        return (-(q @ eq[:, :3].T + eq[:, 3])).min(1)
    return np.full(len(q), -1.0)
def support_pts(s):
    k = s["kind"]
    if k == "box":
        h = np.array(s["half_extents_m"], float)
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
    if k in ("cylinder", "annular_tube"):
        if s.get("end_clip_planes"):
            return local_samples(s, 6000)
        ro = s.get("outer_radius_m", s.get("radius_m")); hl = s["half_length_m"]
        t2 = np.linspace(0, 2 * np.pi, 192, endpoint=False)
        return np.r_[np.c_[ro * np.cos(t2), ro * np.sin(t2), np.full(192, hl)], np.c_[ro * np.cos(t2), ro * np.sin(t2), np.full(192, -hl)]]
    if "vertices_m" in s:
        return np.array(s["vertices_m"], float)
    return None
FIB = None
def fib(n=1500):
    i = np.arange(n) + 0.5; phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
def mtd_upper(sa, Ta, sb, Tb):
    """penetration depth upper bound (mm) of the convex hulls (annulus -> solid cylinder): min over candidate
    directions of the projection overlap. Exact for box/hull pairs (face normals + edge crosses)."""
    global FIB
    if FIB is None: FIB = fib()
    A = support_pts(sa); B = support_pts(sb)
    if A is None or B is None: return None
    A = A @ Ta[0].T + Ta[1]; B = B @ Tb[0].T + Tb[1]
    dirs = [FIB]
    ax = lambda T: [T[0][:, k] for k in range(3)]
    ea = ax(Ta) if sa["kind"] != "convex_hull" else []
    eb = ax(Tb) if sb["kind"] != "convex_hull" else []
    for s, T in ((sa, Ta), (sb, Tb)):
        if s["kind"] == "convex_hull":
            if "_eq" not in s: s["_eq"] = ConvexHull(np.array(s["vertices_m"], float)).equations
            dirs.append(s["_eq"][:, :3] @ T[0].T)
        elif s["kind"] in ("cylinder", "annular_tube"):
            dirs.append(T[0][:, 2][None])
        else:
            dirs.append(np.array(ax(T)))
    cr = [np.cross(u, v) for u in ea + [Ta[0][:, 2]] for v in eb + [Tb[0][:, 2]]]
    cr = [c / np.linalg.norm(c) for c in cr if np.linalg.norm(c) > 1e-9]
    if cr: dirs.append(np.array(cr))
    D = np.concatenate(dirs)
    pa = A @ D.T; pb = B @ D.T
    ov = np.minimum(pa.max(0) - pb.min(0), pb.max(0) - pa.min(0))
    return float(ov.min()) * 1e3
def interior_pts(s, n):
    p = local_samples(s, n)
    return p
def sep_upper(sa, Ta, sb, Tb, ndir=240):
    """sampled minimum separating translation (mm) for any leaf pair (annulus is the true non-convex solid):
    min over directions of the bisected smallest t with no sample of either leaf inside the other."""
    pa = interior_pts(sa, 2500) @ Ta[0].T + Ta[1]; pb = interior_pts(sb, 2500) @ Tb[0].T + Tb[1]
    def hit(t, d):
        a = pa + t * d
        if (depth_in(sb, (a - Tb[1]) @ Tb[0]) > 0).any(): return True
        b = pb - t * d
        return bool((depth_in(sa, (b - Ta[1]) @ Ta[0]) > 0).any())
    if not hit(0.0, np.zeros(3)): return 0.0
    D = np.r_[fib(ndir), Ta[0].T, -Ta[0].T, Tb[0].T, -Tb[0].T]
    best = 0.02
    for d in D:
        lo, hi = 0.0, best
        if hit(hi, d): continue
        for _ in range(14):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if hit(m, d) else (lo, m)
        best = hi
    return best * 1e3
def dir_upper(sa, Ta, sb, Tb, n):
    """upper bound (mm) on the translation along +-n that separates the leaves: convex hull projection overlap
    (annulus -> its solid hull) and, for annular leaves, the sampled separation along +-n; max over the two signs."""
    A = support_pts(sa); B = support_pts(sb)
    A = A @ Ta[0].T + Ta[1]; B = B @ Tb[0].T + Tb[1]
    pa, pb = A @ n, B @ n
    conv = max(pa.max() - pb.min(), pb.max() - pa.min()) * 1e3
    if "annular_tube" not in (sa["kind"], sb["kind"]):
        return conv
    qa = interior_pts(sa, 2500) @ Ta[0].T + Ta[1]; qb = interior_pts(sb, 2500) @ Tb[0].T + Tb[1]
    def hit(t, d):
        if (depth_in(sb, (qa + t * d - Tb[1]) @ Tb[0]) > 0).any(): return True
        return bool((depth_in(sa, (qb - t * d - Ta[1]) @ Ta[0]) > 0).any())
    best = []
    for d in (n, -n):
        lo, hi = 0.0, 0.02
        if hit(hi, d): best.append(20.0); continue
        if not hit(0.0, d): best.append(0.0); continue
        for _ in range(16):
            m = 0.5 * (lo + hi); lo, hi = (m, hi) if hit(m, d) else (lo, m)
        best.append(hi * 1e3)
    return min(conv, max(best))
def oracle(sa, Ta, sb, Tb):
    best = 0.0
    for s1, T1, s2, T2 in ((sa, Ta, sb, Tb), (sb, Tb, sa, Ta)):
        p = local_samples(s1)
        if p is None: continue
        w = p @ T1[0].T + T1[1]
        d = depth_in(s2, (w - T2[1]) @ T2[0])
        if d.size: best = max(best, float(d.max()) * 1e3)
    return best
def qmul(a, b):
    a1, b1, c1, d1 = a; a2, b2, c2, d2 = b
    return np.array([a1*a2-b1*b2-c1*c2-d1*d2, a1*b2+b1*a2+c1*d2-d1*c2, a1*c2-b1*d2+c1*a2+d1*b2, a1*d2+b1*c2-c1*b2+d1*a2])
def rand_quat(tilt_only):
    if not tilt_only:
        q = rng.normal(size=4); return q / np.linalg.norm(q)
    s = np.sqrt(.5)
    base = [np.array([1, 0, 0, 0.]), np.array([0, 1, 0, 0.]), np.array([s, s, 0, 0]), np.array([s, 0, s, 0]), np.array([s, 0, 0, s])][rng.integers(5)]
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax); ang = np.radians(rng.uniform(0, 8))
    q = qmul(np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax], base)
    return q / np.linalg.norm(q)

out = open(OUT, "a"); flagged = 0; tested = 0
for trial in range(N):
    pa, pb = A_IDS[rng.integers(len(A_IDS))], B_IDS[rng.integers(len(B_IDS))]
    ma, mb = MAN[pa], MAN[pb]
    LB = [i for i, s in enumerate(mb["shapes"]) if s["kind"] in ("annular_tube", "cylinder", "convex_hull", "box")]
    if WALL:
        LB = [i for i, s in enumerate(mb["shapes"]) if s["kind"] in ("annular_tube", "cylinder")] or LB
    lb = int(LB[rng.integers(len(LB))]); la = int(rng.integers(len(ma["shapes"])))
    if WALL:
        LA = [i for i, s in enumerate(ma["shapes"]) if s["kind"] == "box"]
        if LA: la = int(LA[rng.integers(len(LA))])
    qa = rand_quat(rng.uniform() < 0.8); Ra = R(qa)
    tlb = leaf_T(mb["shapes"][lb])[1]; tla = leaf_T(ma["shapes"][la])[1]
    base = np.array([0.0, 0.0, 0.5])
    off = rng.normal(size=3); off /= np.linalg.norm(off); off *= rng.uniform(0.5, 6.0) * 1e-3
    if WALL:
        # A's box leaf centre placed around the tube wall: radial distance ro +- 2 mm, axial within the tube
        sb = mb["shapes"][lb]; Rlb = leaf_T(sb)[0]
        ro = sb.get("outer_radius_m", sb.get("radius_m")); th = rng.uniform(0, 2 * np.pi)
        loc = np.array([np.cos(th), np.sin(th), 0.0]) * (ro + rng.uniform(-2e-3, 2e-3)) + np.array([0, 0, rng.uniform(-1, 1) * sb["half_length_m"]])
        off = Rlb @ loc
    xa = base + tlb + off - Ra @ tla
    w = legophys.World.from_catalog_part(TXT[pa], xyz=xa.tolist(), wxyz=qa.tolist())
    w.add_catalog_part(TXT[pb], base.tolist(), [1, 0, 0, 0])
    w.set_velocities([[0] * 6, [0] * 6])
    w.step(1)
    rows = [c for c in w.cached_pile_contact_geometry() if sorted(c["pair"]) == [1, 2] and c["solver_eligible"]]
    eng = {}; engn = {}
    for r in rows:
        sa_, sb_ = r["subshapes"] if r["pair"][0] == 1 else r["subshapes"][::-1]
        dpt = -r["signed_gap_m"] * 1e3
        if dpt > eng.get((sa_, sb_), -1e9):
            eng[(sa_, sb_)] = dpt
        engn.setdefault((sa_, sb_), []).append((dpt, (Ra @ np.array(r["normal_body1"], float)) if r["pair"][0] == 1 else np.array(r["normal_body1"], float)))
    pairs = {k for k, v in eng.items() if v > TOL} | {(la, lb)}
    for (i, j) in sorted(pairs):
        si, sj = ma["shapes"][i], mb["shapes"][j]
        Ti = (Ra @ leaf_T(si)[0], Ra @ leaf_T(si)[1] + xa); Tj = (leaf_T(sj)[0], leaf_T(sj)[1] + base)
        o = oracle(si, Ti, sj, Tj); e = eng.get((i, j))
        ub = None
        cap = None
        worst = None
        for dpt, nw in sorted(engn.get((i, j), []), key=lambda x: -x[0])[:3]:
            if dpt <= TOL: break
            du = dir_upper(si, Ti, sj, Tj, nw / np.linalg.norm(nw))
            if worst is None or dpt - du > worst[0] - worst[1]:
                worst = (dpt, du)
        if worst: e, cap = worst
        tested += 1
        kind = None
        if worst and e - cap > TOL: kind = "over"
        elif o > TOL and (eng.get((i, j)) is None or o - max(eng.get((i, j)), 0) > TOL): kind = "under"; e = eng.get((i, j))
        if kind:
            flagged += 1
            out.write(json.dumps({"kind": kind, "A": pa, "B": pb, "leafA": i, "leafB": j, "kindA": si["kind"], "kindB": sj["kind"],
                                  "row_depth_mm": e, "oracle_mm": round(o, 4), "upper_mm": None if cap is None else round(cap, 4),
                                  "xyz": xa.tolist(), "wxyz": qa.tolist(),
                                  "seed": SEED, "trial": trial}) + "\n"); out.flush()
print("trials", N, "leaf pairs tested", tested, "flagged", flagged)
