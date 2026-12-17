"""Sweep ensemble probe for rolling_resistance_bar_30374_law (coordinator): run the scene once per
LEGOPHYS_SUBSTEP_SWEEPS value (fresh worker process each, so the env is read at build) and collect a_fit.
usage: python rolling_sweep.py WHEEL TAG [sweeps=112,120,128,136,144,256]  -> one JSON line"""
import json, os, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run
wheel, tag = sys.argv[1], sys.argv[2]
sweeps = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "112,120,128,136,144,256").split(",")]
eng = run.venv_for(wheel)
vals = {}
for s in sweeps:
    r = run.run_scene(eng, "rolling_resistance_bar_30374_law_single", {"LEGOPHYS_SUBSTEP_SWEEPS": str(s)}, 240)
    vals[s] = r.get("details", {}).get("a_fit_mm_s2", float("nan"))
a = list(vals.values())
print(json.dumps({"tag": tag, "native": eng["native_sha256"][:8], "a_fit": vals, "median": statistics.median(a),
                  "min": min(a), "max": max(a), "a_law": 40.87}))
