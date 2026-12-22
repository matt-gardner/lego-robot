"""Build tabletop piles from a catalog-owner pile-eligible list, native Rust dynamics only.

Input is an immutable pile-eligible list (schema pile-eligible-parts-v1) whose
every manifest hash is verified before and after the build. The running
legophys native binary must equal the list's recorded engine. Placement uses
the engine's own local collision bounds per part (the new primitive manifests
carry no validation.geometry.bounds_m). No MuJoCo stepping is used.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import legophys
import legophys._native

from so101.pile_catalog import publish_catalog, store_for

TABLE_Z = -.003
DT = .002


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def orientation(rng):
    q = np.array([math.cos(y := rng.uniform(0, math.pi)), 0, 0, math.sin(y)])
    r = rng.random()
    if r < .15:    # on its side
        q = qmul(q, [math.cos(math.pi/4), math.sin(math.pi/4), 0, 0])
    elif r < .25:  # upside down
        q = qmul(q, [0, 1, 0, 0])
    return q / np.linalg.norm(q)


def corners(bounds):
    lo, hi = np.asarray(bounds)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def load_list(path):
    raw = Path(path).read_bytes()
    listing = json.loads(raw)
    if listing.get("schema") != "pile-eligible-parts-v1":
        raise ValueError("unexpected pile-eligible schema")
    native = sha(Path(legophys._native.__file__).read_bytes())
    if legophys.__version__ != listing["engine"]["version"] or native != listing["engine"]["native_sha256"]:
        raise RuntimeError("running engine differs from the list's verified engine")
    parts = {}
    for item in listing["parts"]:
        text = Path(item["manifest"]).read_bytes()
        if sha(text) != item["sha256"]:
            raise RuntimeError(f"manifest hash mismatch: {item['manifest']}")
        w = legophys.World.from_catalog_part(text.decode(), xyz=[0., 0., 1.], wxyz=[1., 0., 0., 0.])
        props = w.body_mass_properties()
        if len(props) != 1:
            raise RuntimeError("catalog part did not load as one body")
        parts[item["part_id"]] = {"text": text.decode(), "sha256": item["sha256"], "manifest": item["manifest"],
                                  "bounds_m": props[0]["collision_bounds_m"], "mass_kg": props[0]["mass_kg"]}
    return raw, listing, parts, native


def build_pile(rng, parts, count, settle_s):
    ids = rng.choice(sorted(parts), size=count, replace=True)
    cells, plan, world = {}, [], None
    for pid in ids:
        q = orientation(rng)
        pts = corners(parts[pid]["bounds_m"]) @ rot(q).T
        cell = (int(rng.integers(0, 3)), int(rng.integers(0, 3)))
        floor = cells.get(cell, TABLE_Z)
        xy = (np.array(cell) - 1.) * .035 + rng.uniform(-.006, .006, 2)
        z = floor - pts[:, 2].min() + .004
        cells[cell] = z + pts[:, 2].max()
        xyz = [float(xy[0]), float(xy[1]), float(z)]
        if world is None:
            world = legophys.World.from_catalog_part(parts[pid]["text"], xyz=xyz, wxyz=q.tolist())
        else:
            world.add_catalog_part(parts[pid]["text"], xyz, q.tolist())
        plan.append({"part_id": str(pid), "xyz_m": xyz, "wxyz": q.tolist(), "manifest_sha256": parts[pid]["sha256"]})
    world.configure_settlement(1., max_motion_m=1e-4)
    steps = math.ceil(settle_s/DT)
    for first in range(0, steps, 50):
        world.step(min(50, steps-first))
        if first > 1000 and world.settlement(criterion="path")["settled"]:
            break
    poses = np.asarray(world.poses())
    settlement = world.settlement(criterion="path")
    contacts = world.current_contacts()
    deepest_mm = max([-g for _, _, g in contacts], default=0.) * 1e3
    stacked = int(sum(1 for p in poses if p[2] > .012))
    checks = {"finite": bool(np.isfinite(poses).all() and settlement["finite"]),
              "settled": bool(settlement["settled"]),
              "origins_above_table": bool(poses[:, 2].min() >= TABLE_Z - 1e-3),
              "on_table_region": bool(np.abs(poses[:, :2]).max() <= .25),
              "deepest_overlap_le_1mm": bool(deepest_mm <= 1.)}
    return {"plan": plan, "final_poses_xyzwxyz": poses.tolist(), "simulated_s": world.time,
            "ticks": world.tick, "settlement": settlement, "deepest_overlap_mm": deepest_mm,
            "overlap_count": len(contacts), "parts_resting_above_12mm": stacked,
            "checks": checks, "passed": all(checks.values()), "dt_s": world.dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eligible", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--catalog-store", type=Path, default=None)
    ap.add_argument("--piles", type=int, default=20)
    ap.add_argument("--min-parts", type=int, default=6)
    ap.add_argument("--max-parts", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settle-s", type=float, default=12.)
    a = ap.parse_args()
    raw, listing, parts, native = load_list(a.eligible)
    a.output.mkdir(parents=True, exist_ok=False)
    engine = {"engine": "legophys", "version": legophys.__version__, "native_sha256": native,
              "wheel": listing["engine"].get("wheel"),
              "note": "0.6.1 is a development engine (catalog-annular-runtime-001), NOT the collector's pinned engine"}
    source = {"path": str(a.eligible), "sha256": sha(raw), "material": listing.get("material")}
    catalog, _ = publish_catalog(store_for(a.output, a.catalog_store),
                                 {p: v["sha256"] for p, v in parts.items()},
                                 lambda p: parts[p]["text"].encode())
    rng = np.random.default_rng(a.seed)
    attempts, n, k = [], 0, 0
    while n < a.piles and k < a.piles * 3:
        k += 1
        r = build_pile(rng, parts, int(rng.integers(a.min_parts, a.max_parts+1)), a.settle_s)
        row = {"attempt": k, "passed": r["passed"], "checks": r["checks"], "parts": len(r["plan"])}
        if r["passed"]:
            n += 1
            d = a.output / f"pile_{n:04d}"
            d.mkdir()
            (d / "pile.json").write_text(json.dumps({"schema": "rust-catalog-pile-v2", "engine": engine,
                "catalog_id": catalog, "pile_eligible_list": source, "attempt": k, **r}, indent=1))
            row["pile"] = d.name
        attempts.append(row)
        print(json.dumps(row), flush=True)
    if Path(a.eligible).read_bytes() != raw or any(sha(Path(v["manifest"]).read_bytes()) != v["sha256"] for v in parts.values()):
        raise RuntimeError("eligible list or manifest changed during build")
    (a.output / "manifest.json").write_text(json.dumps({"schema": "rust-catalog-pile-set-v2", "engine": engine,
        "pile_eligible_list": source, "seed": a.seed,
        "parts": {p: {k2: v[k2] for k2 in ("manifest", "sha256", "bounds_m", "mass_kg")} for p, v in parts.items()},
        "attempts": attempts, "published_piles": n,
        "limitations": ["Native settled-pile checks only; not grasp, clutch, force or hardware qualification",
                        "Nominal unmeasured material", "No rendered images produced"]}, indent=1))
    print(json.dumps({"parts": len(parts), "piles": n, "attempts": k}))


if __name__ == "__main__":
    main()
