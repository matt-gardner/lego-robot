"""Static-equilibrium feasibility (Coulomb, 16-facet pyramids; default bracket: inscribed for FEASIBLE, circumscribed for INFEASIBLE, else MARGINAL) for a
set of free bodies, all other bodies fixed, using the solver's rows at the
first cold tick (eligible rows only, deduplicated by witness).
usage: equilibrium_lp.py STATE.json BODY[,BODY...] [MU_SCALE=1]
Prints feasible/infeasible and, if infeasible, the minimum mu multiplier
that makes it feasible (bisection)."""
import json, sys
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from lp_scene import Scene
from frozen import apply_static_boxes

st = json.load(open(sys.argv[1]))
free = [int(x) for x in sys.argv[2].split(",")]
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build(); apply_static_boxes(w, st)
P0 = np.asarray(w.poses()).copy()
import os
_rt = int(os.environ.get("LP_ROW_TICK", "0"))   # coordinator: settled-state rows after the initial drop (e.g. 4)
_still = float(os.environ.get("LP_ROW_STILL_UM", "0")) * 1e-6   # rows at the latest tick with free bodies within d of start
if _still > 0:
    _free0 = [int(x) for x in sys.argv[2].split(",")]
    Pst = np.asarray(w.poses()).copy(); last = 0
    snap = None
    for k in range(1, 2001):
        w.step(1)
        Pk = np.asarray(w.poses())
        if max(float(np.linalg.norm(Pk[i - 1, :3] - Pst[i - 1, :3])) for i in _free0) >= _still:
            break
        last = k
    print("still-window last tick", last)
    # rebuild and step to `last` so rows/poses are those of that tick
    sc2 = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; sc2.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc2.build(); apply_static_boxes(w, st)
    _rt = max(last, 1)
if _rt > 1:
    w.step(_rt - 1); P0 = np.asarray(w.poses()).copy()
rows = []
# Row union only over ticks where every free body moved < LP_MOTION_UM (default 1 um) from P0 (coordinator rule:
# a union across a moving body mixes rows from different poses). Tick 1 rows are always used.
lim = float(os.environ.get("LP_MOTION_UM", "1.0")) * 1e-6
used, motion = 0, 0.0
for k in range(int(os.environ.get("TICKS", "1"))):
    w.step(1)
    Pk = np.asarray(w.poses())
    mv = max(float(np.linalg.norm(Pk[i - 1, :3] - P0[i - 1, :3])) for i in free)
    if k > 0 and mv >= lim:
        break
    motion = max(motion, mv); used += 1
    rows += [r for r in w.cached_pile_contact_geometry() if r["solver_eligible"] and (r["pair"][0] in free or r["pair"][1] in free)]
print("row ticks used", used, "max free-body motion um %.3f" % (motion * 1e6))
# Row-completeness probe (coordinator): LP_PROBE_UM=d rebuilds the world with every free body displaced by d along
# each of -z, +-x, +-y (one direction per rebuild), takes one step, and adds any eligible rows of the free bodies
# whose PAIR is not already represented. Contacts within the d skin that the tick-1 query missed thus enter the LP.
_probe = float(os.environ.get("LP_PROBE_UM", "0")) * 1e-6
if _probe > 0:
    have = {tuple(sorted(r["pair"])) for r in rows}
    added = {}
    for dvec in ([0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]):
        scp = Scene()
        for j, b in enumerate(st["bodies"]):
            p = list(b["pose_xyz_wxyz"])
            if (j + 1) in free:
                p = [p[0] + _probe * dvec[0], p[1] + _probe * dvec[1], p[2] + _probe * dvec[2]] + p[3:]
            scp.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
        wp = scp.build(); apply_static_boxes(wp, st); wp.step(1)
        for r in wp.cached_pile_contact_geometry():
            pr = tuple(sorted(r["pair"]))
            if r["solver_eligible"] and (pr[0] in free or pr[1] in free) and pr not in have:
                rows.append(r); added[pr] = added.get(pr, 0) + 1
    print("probe um %.1f added pairs %s" % (_probe * 1e6, sorted(added.items())))
man = [json.load(open(st["bodies"][i - 1]["manifest_path"])) for i in free]


def T(i):
    if i == 0 or i >= 1_000_000:
        # Table body frame: centre (0, 0, -13 mm) (python.rs TABLE_CENTER_MM);
        # static boxes are table leaves in the same frame.
        return np.eye(3), np.array([0., 0., -0.013])
    q = P0[i - 1, 3:]
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(), P0[i - 1, :3]


mu = 0.5
contacts = []  # (a, b, point world, normal world on b pushing from a to b... use n acting on b)
seen = set()
for r in rows:
    a, b = r["pair"]
    Ra, ta = T(a)
    p = Ra @ np.array(r["point_body1_m"]) + ta
    n1 = Ra @ np.array(r["normal_body1"])  # outward of body a: force on b is +n1
    key = (a, b, tuple(np.round(p * 1e5)))
    if key in seen:
        continue
    seen.add(key)
    contacts.append((a, b, p, n1 / np.linalg.norm(n1), r["signed_gap_m"]))
print("rows", len(contacts), "gaps um", sorted(round(c[4] * 1e6, 1) for c in contacts))
K = 16
# LP_PYRAMID (coordinator bracket rule): default "bracket" = inscribed (vertices on the Coulomb circle) for FEASIBLE,
#   circumscribed (1/cos(pi/K)) for INFEASIBLE, else MARGINAL. "inner" (cos(pi/K), old default) is retired/diagnostic.
_PYR = os.environ.get("LP_PYRAMID", "bracket")
_GF_IN, _GF_CIRC = 1.0, 1.0 / np.cos(np.pi / K)
_GF = {"bracket": _GF_IN, "inner": np.cos(np.pi / K), "inscribed": _GF_IN, "circ": _GF_CIRC}[_PYR]
print("pyramid", _PYR, "K", K, "generator factor %.5f" % _GF)


def basis(n):
    t1 = np.cross(n, [1, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1, 0])
    t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return [np.cos(2 * np.pi * k / K) * t1 + np.sin(2 * np.pi * k / K) * t2 for k in range(K)]


com = {}
for i, m in zip(free, man):
    Ri, ti = T(i)
    com[i] = (Ri @ np.array(m["inertial"]["center_of_mass_m"]) + ti, m["inertial"]["mass_kg"])


def feasible(s, gf=None):
    gf = _GF if gf is None else gf
    cols = []
    for a, b, p, n, _ in contacts:
        mu_ab = float(os.environ.get("MU_STATIC", "1.0")) if (a == 0 or a >= 1_000_000 or b >= 1_000_000) else mu
        for d in basis(n):
            f = n + s * mu_ab * gf * d  # pyramid generator
            col = np.zeros(6 * len(free))
            for j, i in enumerate(free):
                sign = 1 if i == b else (-1 if i == a else 0)
                if sign:
                    col[6 * j:6 * j + 3] += sign * f
                    col[6 * j + 3:6 * j + 6] += sign * np.cross(p - com[i][0], f)
            cols.append(col)
    A = np.array(cols).T
    rhs = np.concatenate([np.r_[0, 0, 9.81 * com[i][1], 0, 0, 0] for i in free])
    res = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=rhs, bounds=(0, None), method="highs")
    return res.status == 0


def report(gf, tag):
    ok = feasible(1.0, gf)
    print(tag + "free", free, "static equilibrium feasible at mu=0.5:", ok)
    if ok:
        return True, mu
    lo, hi = 1.0, 20.0
    if not feasible(hi, gf):
        print(tag + "infeasible even at mu x20 (no normal support can balance gravity: missing support)")
        return False, None
    for _ in range(30):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if feasible(m, gf) else (m, hi)
    print(tag + "minimum mu for equilibrium: %.3f" % (mu * hi))
    return False, mu * hi


if _PYR != "bracket":
    report(_GF, "")
else:
    # Canonical (coordinator): FEASIBLE needs the inscribed pyramid (inside the cone); INFEASIBLE needs the
    # circumscribed pyramid (contains the cone); otherwise MARGINAL. Unprefixed lines = inscribed (back-compatible).
    ok_in, mu_in = report(_GF_IN, "")
    if ok_in:
        print("VERDICT FEASIBLE (inscribed pyramid feasible)")
    else:
        ok_c, mu_c = report(_GF_CIRC, "circumscribed: ")
        if ok_c:
            print("VERDICT MARGINAL (inscribed min mu %s, circumscribed feasible)" % ("%.3f" % mu_in if mu_in else "none"))
        else:
            print("VERDICT INFEASIBLE (circumscribed min mu %s)" % ("%.3f" % mu_c if mu_c else "missing support"))
