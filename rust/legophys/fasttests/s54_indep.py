"""s54 pair (2,3): independent depth check. Leaves of 63864px1 (engine 2) and annular leaves of 700b (engine 3).
Samples points inside each 63864px1 leaf (box/hull/cylinder) and measures max depth inside the exact 700b annulus solid
(r_in <= rho <= r_out, |z| <= h) along the escape direction (min over radial-out, radial-in, axial). usage: s54_indep.py TICKS..."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
from frozen import load_state, extract
spec = [s for s in json.load(open("harvested.json")) if "s54_0001" in s["state"] and s["target"] == 18][0]
st = load_state(os.path.join("states", spec["state"]))
sc, ids, _ = extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
man = [json.loads(it[0]) for it in sc.items]
w = sc.build()
ticks = sorted(int(x) for x in sys.argv[1:])

def R(q):
    a, b, c, d = q
    return np.array([[1-2*(c*c+d*d), 2*(b*c-d*a), 2*(b*d+c*a)], [2*(b*c+d*a), 1-2*(b*b+d*d), 2*(c*d-b*a)], [2*(b*d-c*a), 2*(c*d+b*a), 1-2*(b*b+c*c)]])
def leaf_pose(s):
    p = s["pose"]; return R(p["quat"]), np.array(p["xyz"])
def samples(s, n=4000, rng=np.random.default_rng(0)):
    k = s["kind"]
    if k == "box":
        h = np.array(s["half_extents_m"]); u = rng.uniform(-1, 1, (n, 3)) * h
    elif k in ("cylinder", "annular_tube"):
        r = s.get("outer_radius_m", s.get("radius_m")); ri = s.get("inner_radius_m", 0.)
        rho = np.sqrt(rng.uniform(ri**2, r**2, n)); th = rng.uniform(0, 2*np.pi, n)
        u = np.c_[rho*np.cos(th), rho*np.sin(th), rng.uniform(-1, 1, n) * s["half_length_m"]]
    elif "vertices_m" in s:
        V = np.array(s["vertices_m"]); wts = rng.dirichlet(np.ones(len(V)), n); u = wts @ V
    else:
        return None
    Rl, tl = leaf_pose(s); return u @ Rl.T + tl
print("63864px1 leaves:", {i: s["kind"] for i, s in enumerate(man[1]["shapes"])})
print("700b leaves 14-20:", {i: (s["kind"], s.get("outer_radius_m"), s.get("inner_radius_m"), s.get("half_length_m")) for i, s in enumerate(man[2]["shapes"]) if 14 <= i <= 20})
t = 0
for T in ticks:
    w.step(T - t); t = T
    P = np.array(w.poses())
    Ra, ta = R(P[1, 3:]), P[1, :3]; Rb, tb = R(P[2, 3:]), P[2, :3]
    best = {}
    for la, sa in enumerate(man[1]["shapes"]):
        pts = samples(sa)
        if pts is None: continue
        wp = pts @ Ra.T + ta
        for lb in (16, 17, 18):
            sb = man[2]["shapes"][lb]
            Rl, tl = leaf_pose(sb)
            q = ((wp - tb) @ Rb) - tl; q = q @ Rl
            rho = np.hypot(q[:, 0], q[:, 1]); z = q[:, 2]
            ro, ri, h = sb.get("outer_radius_m", sb.get("radius_m")), sb.get("inner_radius_m", 0.), sb["half_length_m"]
            inside = (rho <= ro) & (rho >= ri) & (np.abs(z) <= h)
            if inside.any():
                d = np.minimum.reduce([ro - rho, rho - ri if ri > 0 else np.full_like(rho, np.inf), h - np.abs(z)])
                best[(la, lb)] = max(best.get((la, lb), 0), float(d[inside].max()) * 1e3)
    exact = [(round(x[2] * 1e3, 4)) for x in w.current_contacts_with_methods() if sorted(x[:2]) == [2, 3]]
    print("T", T, "engine exact", exact, "independent depth_mm by (63864 leaf, 700b leaf):", {k: round(v, 4) for k, v in sorted(best.items())})
    if os.environ.get("DUMP"):
        for la in (2, 5):
            sa = man[1]["shapes"][la]; Rla, tla = leaf_pose(sa)
            for lb in (16,):
                sb = man[2]["shapes"][lb]; Rlb, tlb = leaf_pose(sb)
                # box leaf frame -> tube leaf frame
                Rw_a = Ra @ Rla; tw_a = Ra @ tla + ta; Rw_b = Rb @ Rlb; tw_b = Rb @ tlb + tb
                Rrel = Rw_b.T @ Rw_a; trel = Rw_b.T @ (tw_a - tw_b)
                print("  box leaf", la, "half_mm", np.round(np.array(sa["half_extents_m"]) * 1e3, 4).tolist(), "in tube", lb, "frame: t_mm", np.round(trel * 1e3, 4).tolist(), "R", np.round(Rrel, 5).tolist())
