"""F3 RED: annular-tube-only part dropped onto the table, axis vertical vs horizontal.
Usage: python f3_tube_table.py [part_id]. Exit 1 if RED (the part falls through the table)."""
import hashlib, json, math, sys, pathlib
import legophys as l

PIECES = pathlib.Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces")
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
print("legophys", l.__version__, "so_sha256", hashlib.sha256(so.read_bytes()).hexdigest())
part = sys.argv[1] if len(sys.argv) > 1 else "127"
text = (pathlib.Path(part) if part.endswith(".json") else PIECES / f"{part}.json").read_text()
print("manifest_sha256", hashlib.sha256(text.encode()).hexdigest())
for s in json.loads(text)["shapes"]:
    print("shape", s["kind"], s.get("outer_radius_m"), s.get("inner_radius_m"), s.get("half_length_m"), s.get("end_clip_planes"))
h = math.sqrt(0.5)
fail = False
for name, q in {"axis_vertical": [1, 0, 0, 0], "axis_horizontal": [h, h, 0, 0]}.items():
    w = l.World.from_catalog_part(text, xyz=[0, 0, 0.05], wxyz=q) if l.__version__ >= "0.6" else l.World.from_catalog_part(
        json.dumps({**json.loads(text), "shapes": [{k: v for k, v in s.items() if k != "end_clip_planes"} for s in json.loads(text)["shapes"]]}),
        xyz=[0, 0, 0.05], wxyz=q)
    zs = []
    for _ in range(4):
        w.step(500)
        zs.append(round(w.poses()[0][2], 5))
    print(f"{name}: z(m) per 500 steps {zs}  dt={w.dt}  overlaps={w.current_contacts()}")
    fail |= zs[-1] < -0.005
print("RED" if fail else "GREEN")
sys.exit(1 if fail else 0)
