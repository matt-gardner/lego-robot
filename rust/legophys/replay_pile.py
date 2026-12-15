"""Replay a pile.json spawn plan on the installed wheel up to T seconds; report
bodies that fall through the table (z < -0.02 m) with first time, and overlaps.
Usage: python replay_pile.py pile.json T [--keep i,j,...]"""
import hashlib, json, pathlib, sys, time
import legophys as l
PIECES = pathlib.Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces")
pile = json.loads(pathlib.Path(sys.argv[1]).read_text())
T = float(sys.argv[2])
keep = None
if "--keep" in sys.argv:
    keep = set(int(x) for x in sys.argv[sys.argv.index("--keep") + 1].split(","))
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
print("legophys", l.__version__, hashlib.sha256(so.read_bytes()).hexdigest()[:16])
plan = [(i, e) for i, e in enumerate(pile["plan"]) if (keep is None or i in keep) and e["spawn_time_s"] <= T]
plan.sort(key=lambda x: (x[1]["spawn_time_s"], x[0]))
w, body, t0 = None, {}, time.perf_counter()
fell = {}
def check():
    for i, b in body.items():
        if i not in fell and w.poses()[b - 1][2] < -0.02:
            fell[i] = round(w.time, 3)
for i, e in plan:
    if w is not None and e["spawn_time_s"] > w.time:
        while w.time < e["spawn_time_s"] - 1e-9:
            w.step(min(25, round((e["spawn_time_s"] - w.time) / w.dt))); check()
    text = (PIECES / f"{e['part_id']}.json").read_text()
    if w is None:
        w = l.World.from_catalog_part(text, xyz=e["spawn_xyz_m"], wxyz=e["spawn_wxyz"]); body[i] = 1
    else:
        body[i] = w.add_catalog_part(text, e["spawn_xyz_m"], e["spawn_wxyz"])
while w.time < T - 1e-9:
    w.step(25); check()
inv = {b: i for i, b in body.items()}
ov = sorted((round(g * 1e3, 3), str(inv.get(a, "table")), str(inv[b])) for a, b, g in w.current_contacts() if g < -1e-4)
print(json.dumps({"t": round(w.time, 3), "wall_s": round(time.perf_counter() - t0, 1), "parts": len(body),
                  "fell_through_plan_idx_time": {f"{i}:{pile['plan'][i]['part_id']}": t for i, t in sorted(fell.items(), key=lambda x: x[1])},
                  "overlaps_gt_0.1mm(mm,a,b plan idx)": ov[:12]}))
