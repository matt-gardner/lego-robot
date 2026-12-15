"""Two-body repro from a live-generator pile: baseplate at its recorded pose just
before the partner spawns, partner at its spawn pose. Usage:
  repro_pair_from_pile.py PILE_DIR A_INTERNAL B_INTERNAL [seconds]
Prints pair overlap over time and the final value; exit 1 if final > 0.1 mm."""
import json, pathlib, sys
import numpy as np, legophys as l
d = pathlib.Path(sys.argv[1]); a, b = int(sys.argv[2]), int(sys.argv[3])
T = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
pile = json.loads((d / "pile.json").read_text()); rec = np.load(d / "generation-poses.npz")
pieces = d.parent / "pieces"
eb = pile["plan"][b - 1]; ts = eb["spawn_time_s"]
k = int(np.searchsorted(rec["time_s"], ts)) - 1
pa = rec["poses_xyzwxyz"][k, a - 1]
text = lambda e: (pieces / f"{e['part_id']}.json").read_text()
ea = pile["plan"][a - 1]
w = l.World.from_catalog_part(text(ea), xyz=list(map(float, pa[:3])), wxyz=list(map(float, pa[3:])))
w.add_catalog_part(text(eb), eb["spawn_xyz_m"], eb["spawn_wxyz"])
print("legophys", l.__version__, "A", ea["part_id"], "pose t", float(rec["time_s"][k]), "B", eb["part_id"], "spawn", eb["spawn_xyz_m"])
ov = lambda: max([-g for x, y, g in w.current_contacts() if (x, y) == (1, 2)], default=0.) * 1e3
trace = []
while w.time < T - 1e-9:
    w.step(25); trace.append((round(w.time, 2), round(ov(), 3)))
print("trace", [t for t in trace if t[1] > 0.005][:40])
f = ov(); print(f"final {f:.3f} mm"); print("RED" if f > 0.1 else "GREEN"); sys.exit(1 if f > 0.1 else 0)
