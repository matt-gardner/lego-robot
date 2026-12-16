"""s54 (harvested s54_0001 target 18 extract): count ticks where pair (2,3) (63864px1 vs 700b) has engine cold
depth (current_contacts_with_methods, post-step; annulus-aware but uses tube::refine, so it shares A2's
tube.rs ring() end-ring over-report -- NOT an independent truth; see outputs/physics-a-wheels/a2-s54/s54_indep.py)
deeper than 0.5 mm, over 1000 ticks.
rc-0614 + d1-one-sided (gated): 50 deep ticks, episodes 1,8,355,422,516,529,534,896;
same with LEGOPHYS_D1_TWO_SIDED_ONLY=1 and cap-point-reach alone: 9 deep ticks (T1 only, real initial overlap).
usage (from rust/legophys/fasttests): python s54_eps.py"""
import json, os, sys
sys.path.insert(0, ".")
from frozen import load_state, extract
spec = [s for s in json.load(open("harvested.json")) if "s54_0001" in s["state"] and s["target"] == 18][0]
st = load_state(os.path.join("states", spec["state"]))
sc, ids, _ = extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
w = sc.build()
deep = []
for t in range(1000):
    w.step(1)
    e = min([x[2] * 1e3 for x in w.current_contacts_with_methods() if sorted(x[:2]) == [2, 3]] or [0.0])
    if e < -0.5:
        deep.append(t + 1)
eps = [t for i, t in enumerate(deep) if i == 0 or deep[i - 1] != t - 1]
print("deep ticks", len(deep), "episodes start", eps)
