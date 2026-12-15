"""Delta-debug minimiser for a live-generator pile pair overlap.
Usage: minimise_pile_pair.py PILE_DIR A B T THRESHOLD_MM
Keeps internal ids A,B (1-based plan index); removes others while the A/B
overlap at time T stays > THRESHOLD_MM. Prints the minimal keep-list (plan
indices, 1-based) and writes minimal.json next to the output path in /tmp."""
import json, pathlib, sys
import legophys as l
d = pathlib.Path(sys.argv[1]); A, B = int(sys.argv[2]), int(sys.argv[3])
T, thr = float(sys.argv[4]), float(sys.argv[5]) / 1e3
pile = json.loads((d / "pile.json").read_text()); plan = pile["plan"]; pieces = d.parent / "pieces"
texts = {}
def text(pid):
    if pid not in texts: texts[pid] = (pieces / f"{pid}.json").read_text()
    return texts[pid]
def run(keep):
    order = sorted(keep, key=lambda i: (plan[i - 1]["spawn_time_s"], i))
    w, ids = None, {}
    for i in order:
        e = plan[i - 1]
        if w is not None and e["spawn_time_s"] > w.time + 1e-9:
            w.step(round((e["spawn_time_s"] - w.time) / w.dt))
        if w is None:
            w = l.World.from_catalog_part(text(e["part_id"]), xyz=e["spawn_xyz_m"], wxyz=e["spawn_wxyz"]); ids[i] = 1
        else:
            ids[i] = w.add_catalog_part(text(e["part_id"]), e["spawn_xyz_m"], e["spawn_wxyz"])
    if T > w.time: w.step(round((T - w.time) / w.dt))
    return max([-g for x, y, g in w.current_contacts() if {x, y} == {ids[A], ids[B]}], default=0.)
cand = [i for i in range(1, len(plan) + 1) if i not in (A, B) and plan[i - 1]["spawn_time_s"] <= T]
base = run(cand + [A, B]); print("full", round(base * 1e3, 3), "mm with", len(cand) + 2, flush=True)
if base <= thr: sys.exit("does not reproduce")
keep, n = cand, 2
while keep:
    chunk = max(1, len(keep) // n); reduced = False
    for s in range(0, len(keep), chunk):
        trial = keep[:s] + keep[s + chunk:]
        v = run(trial + [A, B])
        if v > thr:
            keep, n, reduced = trial, max(n - 1, 2), True
            print("keep", len(keep), round(v * 1e3, 3), flush=True); break
    if not reduced:
        if chunk == 1: break
        n = min(len(keep), n * 2)
final = run(keep + [A, B])
out = {"pile_dir": str(d), "pair": [A, B], "T": T, "threshold_mm": thr * 1e3, "keep_plan_1based": keep,
       "overlap_mm": final * 1e3, "engine": l.__version__,
       "entries": [dict(plan[i - 1], index=i) for i in sorted(keep + [A, B])]}
p = pathlib.Path(f"/tmp/minimal_{d.name}_{A}_{B}.json"); p.write_text(json.dumps(out, indent=1))
print("MINIMAL", keep, round(final * 1e3, 3), "->", p)
