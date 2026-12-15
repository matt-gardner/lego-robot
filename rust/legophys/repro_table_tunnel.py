"""Table-impact tunnelling probe: single part dropped onto the table at speed v,
several attitudes. Prints final z and whether it fell through (z < -0.05 m)."""
import json, math, pathlib, sys, hashlib
import legophys as l
PIECES = pathlib.Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces")
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
print("legophys", l.__version__, hashlib.sha256(so.read_bytes()).hexdigest()[:16])
bad = 0
for part in sys.argv[1:] or ["2431pzg", "2377"]:
    text = (PIECES / f"{part}.json").read_text()
    for v in (1.5, 2.0, 2.5, 3.0, 4.0):
        h = v * v / 19.62
        res = []
        for k in range(6):
            a = 0.37 * k
            q = [math.cos(a), math.sin(a) * 0.6, math.sin(a) * 0.8, 0.0]
            w = l.World.from_catalog_part(text, xyz=[0, 0, h + 0.03], wxyz=q)
            w.step(round((math.sqrt(2 * (h + 0.03) / 9.81) + 0.3) / w.dt))
            z = w.poses()[0][2]
            res.append(z < -0.05)
        bad += sum(res)
        print(part, "v", v, "fell through in", sum(res), "/ 6 attitudes")
sys.exit(1 if bad else 0)
