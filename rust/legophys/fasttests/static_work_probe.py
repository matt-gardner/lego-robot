"""Break down push_pile_v4_0001_ramp_work_energy's static work on one part into ledger rows.
usage: static_work_probe.py PART_ID T0 T1 OUT.json   (PYTHONPATH=<wheel>)
Per tick in (T0, T1]: every static-partner row on the part, W = J.v_avg + M.w_avg (the gate's form), its source/phase,
and the part's velocity. Summaries: work by (source, phase, partner), positive-work ticks, top rows (full dicts)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_work_energy as pwe

part, T0, T1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
fx = json.load(open(os.path.join(HERE, "fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
names = [p["manifest"]["part_id"] for p in fx["parts"]]
k = names.index(part)
cur, ticks, by_src, top = {}, [], {}, []


def cb(w, ids, tick, ph):
    b = ids[k]
    if ph == "settled":
        return
    if ph == "pre":
        if T0 < tick <= T1:
            w.configure_impulse_ledger(True)
            V = np.asarray(w.velocities()); cur["v0"] = V[b - 1].copy()
        return
    if "v0" not in cur:
        return
    V = np.asarray(w.velocities()); v1 = V[b - 1]; v0 = cur.pop("v0")
    va, oa = (v0[:3] + v1[:3]) / 2, (v0[3:] + v1[3:]) / 2
    led = w.impulse_ledger(b)["last_native_interval"]
    W_t, rows = 0.0, []
    for r in led.get("pairs", []):
        on_b = r["b"]["body_id"] == b
        other = r["a"] if on_b else r["b"]
        if other.get("kind") != "static":
            continue
        s = 1.0 if on_b else -1.0
        J = s * np.asarray(r["impulse_on_b_world_ns"], float)
        M = np.asarray(r["moment_on_b_about_reference_world_nms"] if on_b else r["moment_on_a_about_reference_world_nms"], float)
        Wr = float(J @ va + M @ oa); W_t += Wr
        rp = np.asarray(r["application_point_world_m"]) - np.asarray(r["moment_reference_b_world_m"] if on_b else r["moment_reference_a_world_m"])
        nrm = s * np.asarray(r.get("normal_world", [0, 0, 1]), float)
        vn0 = float(nrm @ (v0[:3] + np.cross(v0[3:], rp))); vn1 = float(nrm @ (v1[:3] + np.cross(v1[3:], rp)))
        r = dict(r, vn_start_mps=vn0, vn_end_mps=vn1)
        key = f'{r.get("source")}|{r.get("phase")}|{other.get("name", other.get("geom", other.get("body_id")))}'
        by_src[key] = by_src.get(key, 0.0) + Wr
        rows.append((Wr, key, vn0, vn1, float(np.asarray(r.get("normal_impulse_on_b_world_ns", [0, 0, 0])) @ np.asarray(r.get("normal_world", [0, 0, 1]))), r.get("signed_gap_m"), r.get("speculative")))
        top.append((Wr, tick, {kk: vv for kk, vv in r.items()}, va.tolist(), oa.tolist()))
    ticks.append({"tick": tick, "W_static_uJ": W_t * 1e6, "v": v1[:3].tolist(), "w": v1[3:].tolist(),
                  "rows": [(x[0] * 1e6,) + tuple(x[1:]) for x in rows]})
    if tick >= T1:
        return "stop"


pwe._replay(fx, cb)
top.sort(key=lambda x: -x[0])
pos = [t for t in ticks if t["W_static_uJ"] > 0]
res = {"part": part, "window": [T0, T1], "W_static_total_uJ": sum(t["W_static_uJ"] for t in ticks),
       "W_by_source_phase_partner_uJ": {kk: v * 1e6 for kk, v in sorted(by_src.items(), key=lambda x: -x[1])},
       "n_ticks": len(ticks), "n_positive_ticks": len(pos),
       "positive_ticks": sorted(pos, key=lambda t: -t["W_static_uJ"])[:25],
       "top_rows": [{"W_uJ": x * 1e6, "tick": t, "row": r, "v_avg": va, "w_avg": oa} for x, t, r, va, oa in top[:12]],
       "per_tick": ticks}
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps({kk: res[kk] for kk in ("W_static_total_uJ", "W_by_source_phase_partner_uJ", "n_ticks", "n_positive_ticks")}, indent=1))
for t in res["positive_ticks"][:10]:
    print(t["tick"], round(t["W_static_uJ"], 4), np.round(t["v"], 4).tolist(), t["rows"][:4])
