"""Summarise arm_pile_cost.py sweep speed traces across dt: peak events (contiguous runs above a speed) and the
time fraction above thresholds. usage: dtconv_summary.py OUT.json run1.json [run2.json ...]"""
import json, sys
import numpy as np

out, runs = sys.argv[1], sys.argv[2:]
res = {}
for f in runs:
    d = json.load(open(f))
    tr = d.get("sweep_speed_trace") or []
    if not tr:
        continue
    t = np.array([x[0] for x in tr]); v = np.array([x[1] for x in tr]); j = np.array([x[2] for x in tr])
    dt = d["dt"]
    ev, cur = [], None
    for k in range(len(v)):
        if v[k] > 0.3:
            if cur is None:
                cur = [k, k]
            cur[1] = k
        elif cur is not None:
            ev.append(cur); cur = None
    if cur is not None:
        ev.append(cur)
    events = []
    for a, b in ev:
        m = a + int(v[a:b + 1].argmax())
        events.append({"t0": float(t[a]), "dur_ms": float((b - a + 1) * dt * 1e3), "peak": float(v[m]), "body": int(j[m]),
                       "bodies": sorted(set(int(x) for x in j[a:b + 1]))})
    events.sort(key=lambda e: -e["peak"])
    res[str(dt)] = {"peak": float(v.max()), "frac_over": {str(s): float((v > s).mean()) for s in (0.05, 0.1, 0.2, 0.3, 0.5)},
                    "p99": float(np.quantile(v, 0.99)), "p999": float(np.quantile(v, 0.999)), "median": float(np.median(v)),
                    "time_over_0p3_ms": float((v > 0.3).sum() * dt * 1e3), "n_events_over_0p3": len(events), "top_events": events[:8]}
json.dump(res, open(out, "w"), indent=1)
for k, r in res.items():
    print(k, "peak %.3f p99 %.3f p999 %.3f med %.4f" % (r["peak"], r["p99"], r["p999"], r["median"]),
          "frac>0.1 %.3f >0.3 %.4f" % (r["frac_over"]["0.1"], r["frac_over"]["0.3"]), "t>0.3 %.0f ms in %d events" % (r["time_over_0p3_ms"], r["n_events_over_0p3"]))
    for e in r["top_events"][:4]:
        print("    ", e)
