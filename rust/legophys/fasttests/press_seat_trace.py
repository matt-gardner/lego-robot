"""Trace why the jawpose press top brick ends on the studs (rel z 11.2) instead of engaged (9.6).
usage (fasttests dir, FIX/LEGOPHYS_JAW_HULLS env as stack_press_ens.py): press_seat_trace.py MEMBER OUT.json
Records every 20-tick step: time, top rel xyz/tilt in the support frame, and the top<->support rows (support-frame
points, normals, gaps, impulses, subshapes). Prints a press-phase summary and the final rows."""
import json, math, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys, scenes

K = int(sys.argv[1]); OUT = sys.argv[2]
SIG = 1e-6
holder = {}
orig_fc = legophys.World.from_compiled.__func__ if hasattr(legophys.World.from_compiled, "__func__") else None
_from = legophys.World.from_compiled


def from_compiled(*a, **kw):
    w = _from(*a, **kw)
    holder["w"] = w
    return w


legophys.World.from_compiled = staticmethod(from_compiled)
log = []
_step = legophys.World.step


def rows_of(w, top, sup):
    P = np.asarray(w.poses())
    Rs = scenes.quat_rot(P[sup][3:]); Rt = scenes.quat_rot(P[top][3:])
    out = []
    for r in w.cached_pile_contact_geometry():
        a, b = r["pair"]
        if {a, b} != {top + 1, sup + 1}:
            continue
        # point on the support body, expressed in the support frame (m -> mm)
        if a == sup + 1:
            pw = np.asarray(r["point_body1_m"]); nw = np.asarray(r["normal_body1"]); ss = r["subshapes"][0]; st = r["subshapes"][1]
        else:
            pw = np.asarray(r["point_body2_m"]); nw = np.asarray(r["normal_body2"]); ss = r["subshapes"][1]; st = r["subshapes"][0]
        out.append(dict(p_sup_mm=(pw * 1e3).round(3).tolist(), n_sup=np.round(nw, 3).tolist(), gap_um=round(r["signed_gap_m"] * 1e6, 2),
                        imp=np.round(r["solver_impulse_world_ns"], 6).tolist(), sub_sup=ss, sub_top=st, pair=[a, b]))
    return out


def step(self, n=1):
    _step(self, n)
    w = holder.get("w")
    if w is None or "ids" not in holder:
        return
    top, sup = holder["ids"]
    P = np.asarray(w.poses())
    Rs = scenes.quat_rot(P[sup][3:])
    rel = Rs.T @ (P[top][:3] - P[sup][:3])
    zt = scenes.quat_rot(P[top][3:])[:, 2]
    tilt = math.degrees(math.acos(min(1.0, abs(float(zt @ Rs[:, 2])))))
    log.append(dict(t=round(w.time, 3), rel_mm=(rel * 1e3).round(4).tolist(), tilt=round(tilt, 4),
                    rows=rows_of(w, top, sup) if len(log) % 5 == 0 else None))


legophys.World.step = step
_add = legophys.World.add_catalog_part


def add(self, *a, **kw):
    i = _add(self, *a, **kw)
    holder.setdefault("added", []).append(i - 1)
    if len(holder["added"]) == 2:
        holder["ids"] = tuple(holder["added"])
    return i


legophys.World.add_catalog_part = add
src = os.path.join(scenes.HERE, "fixtures", os.environ["FIX"])
f = json.load(open(src))
if K:
    rng = np.random.default_rng(K)
    for p in f["parts"]:
        p["xyz"] = (np.asarray(p["xyz"], float) + rng.normal(0, SIG, 3)).tolist()
name = f"_tmp_seattrace_{os.getpid()}.json"; path = os.path.join(scenes.HERE, "fixtures", name)
json.dump(f, open(path, "w"))
try:
    r = scenes._stack_place(name)
finally:
    os.remove(path)
w = holder["w"]; top, sup = holder["ids"]
final_rows = rows_of(w, top, sup)
json.dump(dict(member=K, result=r, log=log, final_rows=final_rows), open(OUT, "w"))
print("result", r["metric"], r["details"]["rel_xyz_mm"], r["details"]["tilt_deg"], "seated", r["details"]["top_seated"])
# press-phase summary: rel z trajectory at the coarse samples
for e in log[::25]:
    print(e["t"], e["rel_mm"], e["tilt"])
print("final rows (support frame):", len(final_rows))
for x in sorted(final_rows, key=lambda x: -abs(x["imp"][2]) if x["imp"] else 0)[:24]:
    print(x)
