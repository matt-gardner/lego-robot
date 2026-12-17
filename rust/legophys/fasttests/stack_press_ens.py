"""stack_place_3003_on_3003_press n-member jittered ensemble: both parts' xyz jittered N(0, SIGMA) per member (seeded),
via a temporary fixture copy. Prints each member's metric, top-seated flag, scene pass, rel z, tilt and wall time, then
the median/over-limit/seated counts. The scene passes at metric <= 0.1 mm AND top seated.
usage (fasttests dir): stack_press_ens.py N [SIGMA=1e-6] [TAG]"""
import json, os, sys, time
sys.path.insert(0, ".")
import numpy as np
import scenes
N = int(sys.argv[1]); SIG = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6; TAG = sys.argv[3] if len(sys.argv) > 3 else "x"
src = os.path.join(scenes.HERE, "fixtures", os.environ.get("FIX", "stack_place_3003_press.json"))
fx = json.load(open(src))
vals, seats, passes = [], [], []
ONLY = os.environ.get("MEMBER")
for k in range(N):
    if ONLY is not None and k != int(ONLY): continue
    f = json.loads(json.dumps(fx))
    if k:
        rng = np.random.default_rng(k)
        for p in f["parts"]: p["xyz"] = (np.asarray(p["xyz"], float) + rng.normal(0, SIG, 3)).tolist()
    name = f"_tmp_stackjit_{TAG}_{os.getpid()}_{k}.json"; path = os.path.join(scenes.HERE, "fixtures", name)
    json.dump(f, open(path, "w"))
    t0 = time.time()
    try:
        r = scenes._stack_place(name)
    finally:
        os.remove(path)
    wall = time.time() - t0
    m = r["metric"] if isinstance(r, dict) else r[1]
    det = r.get("details", {}) if isinstance(r, dict) else {}
    seated = det.get("top_seated"); passed = r.get("passed") if isinstance(r, dict) else None
    vals.append(float(m)); seats.append(seated); passes.append(passed)
    rel = det.get("rel_xyz_mm"); tilt = det.get("tilt_deg")
    print(k, round(float(m), 4), f"seated={seated} passed={passed} rel_z_mm={rel[2] if rel else None} "
          f"rel_xy_mm={None if not rel else round(float(np.hypot(rel[0], rel[1])), 3)} "
          f"tilt_deg={tilt if tilt is None else round(float(tilt), 3)} wall_s={wall:.1f}", flush=True)
v = np.asarray(vals)
n_seat = sum(1 for s in seats if s); n_pass = sum(1 for p in passes if p)
print(f"{TAG}: n {N} median {np.median(v):.4f} mean {v.mean():.4f} sd {v.std():.4f} over 0.1: {(v > 0.1).sum()}/{N} "
      f"seated {n_seat}/{len(v)} passed {n_pass}/{len(v)}")
