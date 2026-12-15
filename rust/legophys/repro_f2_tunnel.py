"""F2 RED: 2431pzi falls 11 cm onto 186 and stays interpenetrated.
Inputs: /mnt/dockyard/lego-robot-data/outputs/pile-overlap-repro-003/repro.json
Exit 1 if final pair overlap deeper than 0.1 mm (flag) at 3 s."""
import hashlib, json, pathlib, sys
import legophys as l

R = json.loads(pathlib.Path("/mnt/dockyard/lego-robot-data/outputs/pile-overlap-repro-003/repro.json").read_text())
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
print("legophys", l.__version__, "so_sha256", hashlib.sha256(so.read_bytes()).hexdigest())

def manifest(b):
    text = pathlib.Path(b["manifest"]).read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == b["manifest_sha256"]
    if l.__version__ < "0.6":
        m = json.loads(text)
        for s in m["shapes"]:
            s.pop("end_clip_planes", None)
        text = json.dumps(m)
    return text

b1, b2 = R["bodies"]
w = l.World.from_catalog_part(manifest(b1), xyz=b1["xyz"], wxyz=b1["wxyz"])
w.add_catalog_part(manifest(b2), b2["xyz"], b2["wxyz"])
worst, trace = 0.0, []
for k in range(300):
    w.step(5)
    gap = min([g for a, b, g in w.current_contacts() if (a, b) == (1, 2)], default=0.0)
    worst = min(worst, gap)
    if k % 10 == 9 or gap < -1e-4 and len(trace) < 60:
        trace.append((round(w.time, 3), round(gap * 1000, 3)))
final = min([g for a, b, g in w.current_contacts() if (a, b) == (1, 2)], default=0.0)
print("trace (t s, pair gap mm):", trace)
print(f"worst {worst*1000:.3f} mm, final {final*1000:.3f} mm")
print("RED" if final < -1e-4 else "GREEN")
sys.exit(1 if final < -1e-4 else 0)
