"""F4 repro 004: tile 2431p78 sinks into baseplate 210 (17-part subset replay).
Exit 1 if the final pair overlap exceeds 0.1 mm. Prints first time > 0.1 mm."""
import hashlib, json, pathlib, sys
import legophys as l
D = pathlib.Path("/mnt/dockyard/lego-robot-data/outputs/pile-stud-sink-repro-004")
PIECES = pathlib.Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces")
m = json.loads((D / "minimal-subset.json").read_text())
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
print("legophys", l.__version__, "so", hashlib.sha256(so.read_bytes()).hexdigest()[:16])
entries = sorted(m["minimal_others"] + m["target_entries"], key=lambda e: (e["spawn_time_s"], e["index"]))
w, ids = None, {}
for e in entries:
    text = (PIECES / f"{e['part_id']}.json").read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == e["manifest_sha256"], e["part_id"]
    if w is not None and e["spawn_time_s"] > w.time:
        w.step(round((e["spawn_time_s"] - w.time) / w.dt))
    if w is None:
        w = l.World.from_catalog_part(text, xyz=e["spawn_xyz_m"], wxyz=e["spawn_wxyz"]); ids[e["index"]] = 1
    else:
        ids[e["index"]] = w.add_catalog_part(text, e["spawn_xyz_m"], e["spawn_wxyz"])
ia, ib = (ids[e["index"]] for e in m["target_entries"])
def ov():
    return max([-g for x, y, g in w.current_contacts() if {x, y} == {ia, ib}], default=0.)
first, worst = None, 0.
while w.time < m["total_s"] - 1e-9:
    w.step(round(0.05 / w.dt))
    o = ov(); worst = max(worst, o)
    if first is None and o > 1e-4:
        first = round(w.time, 2)
final = ov()
allov = sorted((round(g * 1e3, 3), x, y) for x, y, g in w.current_contacts() if g < -1e-4)
print(f"pair {m['target_pair']} first>0.1mm t={first} worst {worst*1e3:.3f} final {final*1e3:.3f} mm; all >0.1mm: {allov[:6]}")
print("RED" if final > 1e-4 else "GREEN")
sys.exit(1 if final > 1e-4 else 0)
