"""Dense-pile top-part audit: for each uncovered part (nothing above it within its footprint + 3 mm, pile_pick.exposure
margin 3 mm depth 0), report tilt of its nearest-up body axis, tilt direction, dims along body axes, and whether a
PART-FRAME grasp exists: approach along the part's up axis u, jaws closing along another body axis with width
<= MAX_GRASP_WIDTH. Pile placement (OFFSET) is not used here: radii are reported relative to pile centre.
usage: PILE=<pile dir> python dense_audit.py"""
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_pick import shape_points, world_points, exposure, quat_rot
import pick_plan as pp

PILE = Path(os.environ["PILE"])


def audit(pile_dir):
    pj = json.loads((pile_dir / "pile.json").read_text())
    texts = [(pile_dir.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    P = np.asarray(pj["final_poses_xyzwxyz"], float)
    wp = world_points(P, [shape_points(t) for t in texts])
    cen = np.vstack(wp)[:, :2].mean(0)
    out = []
    for i in range(len(P)):
        if exposure(i, wp, margin=0.003, depth=0.0)[0]:
            continue
        R = quat_rot(P[i][3:]); k = int(np.argmax(np.abs(R[2, :]))); u = R[:, k] * np.sign(R[2, k])
        loc = np.asarray(shape_points(texts[i])); ext = loc.max(0) - loc.min(0)
        widths = {ax: float(ext[ax]) for ax in range(3) if ax != k}
        out.append(dict(i=i, part=pj["plan"][i]["part_id"], tilt_deg=round(math.degrees(math.acos(min(1, u[2]))), 1),
                        tilt_dir_deg=round(math.degrees(math.atan2(u[1], u[0])), 1), top_mm=round(float(wp[i][:, 2].max()) * 1e3, 1),
                        r_from_centre_mm=round(float(np.linalg.norm(wp[i][:, :2].mean(0) - cen)) * 1e3, 1),
                        up_ext_mm=round(float(ext[k]) * 1e3, 1), widths_mm={a: round(v * 1e3, 1) for a, v in widths.items()},
                        mass_g=round(json.loads(texts[i])["inertial"].get("mass_kg", 0) * 1e3, 2),
                        grippable=any(v <= pp.MAX_GRASP_WIDTH for v in widths.values())))
    return out, len(P), cen


if __name__ == "__main__":
    rows, n, cen = audit(PILE)
    print(PILE, "parts", n, "uncovered", len(rows), "pile centre", np.round(cen, 3))
    for r in sorted(rows, key=lambda r: -r["top_mm"]):
        print(json.dumps(r))
