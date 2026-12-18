"""Top-view + robot-view (from the base, looking +x) diagram of a pile at its placement with each uncovered grippable
top part outlined and labelled with its planner rejection reasons (pick_plan.WHY rows). PIL only.
usage: unreach_diag.py PLAN.jsonl OUT.png"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_pick import shape_points, world_points
import dense_tilt, dense_audit
from scipy.spatial import ConvexHull

plan = json.loads(open(sys.argv[1]).read().splitlines()[-1])
pile = Path(plan["pile"])
pj = json.loads((pile / "pile.json").read_text())
texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
P = dense_tilt._place_P(np.asarray(pj["final_poses_xyzwxyz"], float), math.radians(plan["PILE_YAW_DEG"]), np.array([plan["OFFX"], plan["OFFY"]]))
wp = world_points(P, [shape_points(t) for t in texts])
rows, n, _ = dense_audit.audit(pile)
unc = {r["i"]: r for r in rows}
why = {}
for w_ in plan["why"]:
    why.setdefault(int(w_[0]), []).append(w_[3] if len(w_) > 3 else str(w_[-1]))
W, H = 1400, 700
im = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im)
# left: top view, world x right->up? use x to the right, y up; scale 1.6 px/mm, centre on pile
allp = np.vstack(wp)
cx, cy = allp[:, 0].mean(), allp[:, 1].mean()
S = 1.6e3


def top(p):
    return (350 + (p[0] - cx) * S, 360 - (p[1] - cy) * S)


for r_, col in ((0.14, (200, 120, 120)), (0.29, (200, 120, 120))):
    for a in np.linspace(-math.pi, math.pi, 360):
        x, y = top((r_ * math.cos(a), r_ * math.sin(a))); dr.point((x, y), fill=col)
x0, y0 = top((0, 0)); dr.ellipse([x0 - 5, y0 - 5, x0 + 5, y0 + 5], fill=(0, 0, 0)); dr.text((x0 + 6, y0), "arm base", fill=(0, 0, 0))
for i in range(n):
    pts = wp[i][:, :2]
    try:
        h = ConvexHull(pts); poly = [top(pts[v]) for v in h.vertices]
    except Exception:
        continue
    if i in unc:
        reasons = sorted(set(why.get(i, []))) or (["not grippable (width)"] if not unc[i]["grippable"] else ["flat: rejected (reach/width/swept)"])
        dr.polygon(poly, outline=(220, 0, 0), fill=(255, 220, 220))
        c = np.mean(poly, axis=0); dr.text((c[0] - 10, c[1] - 6), f"{i} {', '.join(reasons)[:40]}", fill=(120, 0, 0))
    else:
        dr.polygon(poly, outline=(170, 170, 170))
dr.text((10, 10), f"{pile.parent.name}  placement yaw {plan['PILE_YAW_DEG']:.0f} deg, offset ({plan['OFFX']:.3f},{plan['OFFY']:.3f}) m  "
                  f"-- TOP VIEW (x right, y up). pink = uncovered top parts with planner rejection reasons; grey = covered", fill=(0, 0, 0))
dr.text((10, 26), "red dotted arcs = reach annulus r 0.14 / 0.29 m", fill=(160, 60, 60))
# right: view from the robot base along the pile direction (radial distance -> right, z -> up)
az = math.atan2(cy, cx)
u = np.array([math.cos(az), math.sin(az)])


def side(p):
    return (760 + (p[0] * u[0] + p[1] * u[1] - 0.10) * 2.6e3, 620 - p[2] * 2.6e3)


dr.line([side((0.10 * u[0], 0.10 * u[1], 0)), side((0.32 * u[0], 0.32 * u[1], 0))], fill=(0, 0, 0))
for rr in (0.14, 0.29):
    x, y = side((rr * u[0], rr * u[1], 0)); dr.line([x, y, x, y - 200], fill=(200, 120, 120))
for i in range(n):
    q = np.c_[wp[i][:, :2] @ u, wp[i][:, 2]]
    try:
        h = ConvexHull(q); poly = [side((q[v, 0] * u[0], q[v, 0] * u[1], q[v, 1])) for v in h.vertices]
    except Exception:
        continue
    dr.polygon(poly, outline=(220, 0, 0) if i in unc else (170, 170, 170), fill=(255, 220, 220) if i in unc else None)
dr.text((760, 40), "SIDE VIEW from the arm base (radial distance right, height up); red lines = r 0.14 / 0.29 m", fill=(0, 0, 0))
cnt = {}
for i in unc:
    for r_ in set(why.get(i, [])) or {"flat/other"}:
        cnt[r_] = cnt.get(r_, 0) + 1
dr.text((760, 60), "reasons (uncovered parts): " + ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items())), fill=(120, 0, 0))
dr.text((760, 76), f"counts_tilted {plan.get('counts_tilted')}", fill=(0, 0, 0))
dr.text((760, 92), f"counts_flat {plan.get('counts_flat')}", fill=(0, 0, 0))
im.save(sys.argv[2])
print("wrote", sys.argv[2], cnt)
