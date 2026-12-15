"""F4 static probe: tile 2431p78 placed flat on baseplate 210's stud tops, pre-sunk
by s mm (no impact), optionally loaded by a second 210 laid on top. Reports the
tile/baseplate overlap after 0, 0.1, 0.5 and 2 s. Exit 1 if any final overlap > 0.1 mm."""
import json, pathlib, sys, hashlib
import legophys as l
P = pathlib.Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces")
BP, TILE = (P / "210.json").read_text(), (P / "2431p78.json").read_text()
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
print("legophys", l.__version__, hashlib.sha256(so.read_bytes()).hexdigest()[:16])
TABLE = -0.003
bz = TABLE + 0.0016          # baseplate origin: hull bottom on the table
stud_top = bz + 0.0016
bad = False
for load in (False, True):
    for s in (0.0, 0.3, 1.0, 1.5):
        for xy in ((0.0, 0.0), (0.004, 0.004), (0.0017, -0.0023)):
            w = l.World.from_catalog_part(BP, xyz=[0, 0, bz], wxyz=[1, 0, 0, 0])
            tz = stud_top + 0.0032 - s / 1000
            w.add_catalog_part(TILE, [xy[0], xy[1], tz], [1, 0, 0, 0])
            if load:
                w.add_catalog_part(BP, [xy[0], xy[1], tz + 0.0016 + 1e-5], [1, 0, 0, 0])
            row = []
            for n in (0, 50, 200, 750):
                if n: w.step(n)
                row.append(round(max([-g for a, b, g in w.current_contacts() if {a, b} == {1, 2}], default=0) * 1e3, 3))
            tbl = round(max([-g for a, b, g in w.current_contacts() if a == 0], default=0) * 1e3, 3)
            bad |= row[-1] > 0.1 or tbl > 0.1
            print(f"load={load} sink={s}mm xy={xy}: tile/bp overlap mm at 0/0.1/0.5/2 s {row}; table max {tbl}")
print("RED" if bad else "GREEN"); sys.exit(1 if bad else 0)
