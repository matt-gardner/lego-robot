"""r3 catalog: inset outer vertical footprint faces by 0.1 mm (real LEGO 8n - 0.2 rule).

Real parts are 0.2 mm narrower than their nominal 8n footprint (2x2 brick = 15.8 mm;
sources: academia.edu "Lego dimensions the measurements"; LUGNET FAQ/Build (Poskanzer);
cailliau.org Lego Dimensions). LDraw/our manifests use the nominal 8n. Only faces lying ON the
part's nominal footprint boundary move: an axis-aligned (x or y, body frame, +Z up) side
face of a box or a planar hull face whose plane coordinate is the part's extreme in that
direction AND is on the 4 mm half-pitch grid. Studs, tubes, cylinders, inner faces and all
vertical (z) dimensions are untouched; manifests with no moved face are copied byte-identical.
Mass properties are recomputed on the r3 geometry with the converter's own function (r2 has no
measured mass; its model is the nominal uniform-ABS analytic union); mass ratio per part in the receipt.

usage: python scripts/inset_footprint.py LIST_R2.json OUT_DIR OUT_LIST.json
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

INSET = 1e-4          # m: half of the 0.2 mm 8n - 0.2 rule
GRID = 4e-3           # m: footprint boundaries lie on the half-pitch grid
TOL = 1e-7            # m: float tolerance on manifest coordinates


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def extents(s):
    """(min xy, max xy) of a shape in the body frame (conservative for curved shapes)."""
    p = np.array(s["pose"]["xyz"]); R = rot(s["pose"]["quat"])
    if s["kind"] == "box":
        h = np.array(s["half_extents_m"])
        c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
        pts = c @ R.T + p
    elif s["kind"] == "convex_hull":
        pts = np.array(s["vertices_m"]) @ R.T + p
    else:
        r = s.get("outer_radius_m", s.get("radius_m", 0.0))
        h = s.get("half_length_m", s.get("half_height_m", 0.0))
        pts = np.array([[sx * r, sy * r, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) @ R.T + p
    return pts[:, :2].min(0), pts[:, :2].max(0)


def inset_part(m):
    lo = np.full(2, np.inf); hi = np.full(2, -np.inf)
    for s in m["shapes"]:
        a, b = extents(s); lo = np.minimum(lo, a); hi = np.maximum(hi, b)
    bounds = []   # (axis, sign, coordinate)
    for ax in (0, 1):
        for sign, e in ((-1, lo[ax]), (1, hi[ax])):
            if abs(e / GRID - round(e / GRID)) * GRID <= TOL:
                bounds.append((ax, sign, e))
    moved = []
    for i, s in enumerate(m["shapes"]):
        R = rot(s["pose"]["quat"]); p = np.array(s["pose"]["xyz"])
        if s["kind"] == "box":
            h = np.array(s["half_extents_m"], dtype=float)
            for k in range(3):
                for fs in (-1, 1):
                    n = R[:, k] * fs
                    for ax, sign, e in bounds:
                        if abs(n[ax] - sign) <= 1e-9 and abs((p + n * h[k])[ax] - e) <= TOL:
                            h[k] -= INSET / 2
                            p = p - n * (INSET / 2)
                            moved.append({"shape": i, "kind": "box", "axis": "xy"[ax], "side": sign})
            if any(mv["shape"] == i for mv in moved):
                s["half_extents_m"] = h.tolist(); s["pose"]["xyz"] = p.tolist()
        elif s["kind"] == "convex_hull":
            V = np.array(s["vertices_m"], dtype=float); W = V @ R.T + p
            for ax, sign, e in bounds:
                on = np.abs(W[:, ax] - e) <= TOL
                if on.sum() < 2:
                    continue
                # a vertical planar face, or a vertical edge (chamfered/rounded corner hulls: the
                # part's corner edge lies on the footprint boundary); must span z
                F = W[on]
                if np.ptp(F[:, 2]) <= TOL:
                    continue
                W[on, ax] -= sign * INSET
                moved.append({"shape": i, "kind": "convex_hull", "axis": "xy"[ax], "side": sign, "vertices": int(on.sum())})
            if any(mv["shape"] == i for mv in moved):
                s["vertices_m"] = ((W - p) @ R).tolist()
    return moved, [(int(a), int(sg), float(e)) for a, sg, e in bounds]


def r3_inertial(shapes, model):
    """Same computation as scripts/pile_eligible_277.py (rust_catalog_general.inertial)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import so101.rust_catalog_general as G
    from scipy.spatial.transform import Rotation
    inert = G.inertial([{k: v for k, v in s.items() if k not in ("role", "primitive")} for s in shapes])
    T = np.asarray(inert["tensor_kg_m2"]); diag, axes = np.linalg.eigh(T)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return {"mass_kg": inert["mass_kg"], "center_of_mass_m": inert["center_of_mass_m"],
            "principal_axes_wxyz": Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),
            "diagonal_kg_m2": diag.tolist(), "model": model}


def main():
    lst, outd, outl = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if outl.exists():
        raise SystemExit(f"{outl} exists")
    d = json.loads(lst.read_text())
    receipt = {"rule": "inset outer vertical footprint faces by 0.1 mm (8n - 0.2)", "inset_m": INSET,
               "sources": ["https://www.academia.edu/14757029/Lego_dimensions_the_measurements",
                           "https://www.lugnet.com/~330/FAQ/Build/all",
                           "https://www.cailliau.org/Alphabetical/L/Lego/Dimensions/"],
               "input_list": str(lst), "parts": {}}
    n_moved = 0
    for it in d["parts"]:
        raw = Path(it["manifest"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == it["manifest_sha256"], it["part_id"]
        m = json.loads(raw)
        moved, bounds = inset_part(m)
        receipt["parts"][it["part_id"]] = {"bounds": bounds, "moved": moved, "r2_sha256": it["manifest_sha256"]}
        if not moved:
            continue
        m.setdefault("provenance", {})["r3_footprint_inset"] = {"inset_m": INSET, "faces": len(moved)}
        # Mass properties: r2 has no measured data (model nominal_uniform_ABS_analytic_union);
        # recompute with the same converter function on the r3 geometry (reproduces r2 exactly
        # on r2 geometry).
        old_mass = m["inertial"]["mass_kg"]
        m["inertial"] = r3_inertial(m["shapes"], m["inertial"]["model"])
        receipt["parts"][it["part_id"]]["mass_ratio"] = m["inertial"]["mass_kg"] / old_mass
        text = json.dumps(m).encode(); h = hashlib.sha256(text).hexdigest()
        p = outd / it["part_id"] / f"{h[:20]}.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(text)
        it["manifest"], it["manifest_sha256"] = str(p), h
        receipt["parts"][it["part_id"]]["r3_sha256"] = h
        n_moved += 1
    d["note"] = (d.get("note") or "") + f" | r3 footprint inset: {n_moved} manifests changed (outer side faces -0.1 mm)"
    outl.write_text(json.dumps(d, indent=1))
    (outd / "r3_receipt.json").write_text(json.dumps(receipt, indent=1))
    none = [k for k, v in receipt["parts"].items() if not v["moved"]]
    print("parts", len(d["parts"]), "changed", n_moved, "unchanged", len(none))


if __name__ == "__main__":
    main()
