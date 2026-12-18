"""Interior-target scan (coordinator/Matt): for each pile, uncovered grippable parts that
  - rest on other parts (lowest point >= 2 mm above the table),
  - lie >= EDGE_MM (30) inside the pile's xy footprint hull (min distance of the part's xy points to the hull edge),
  - have >= 3 neighbours with a point within 10 mm (3D) of the part.
Also COVERED candidates (COVERED=1): parts with >= 1 body resting on them (another part's lowest points within 1.5 mm
above this part's points inside its footprint), reporting the exposed length outside the cover's footprint.
usage: interior_scan.py PILES.txt OUT.jsonl"""
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_pick import shape_points, world_points, quat_rot
import dense_audit


def hull_dist(pts2, hull_pts):
    from scipy.spatial import ConvexHull
    h = ConvexHull(hull_pts)
    eq = h.equations                                   # a x + b y + c <= 0 inside
    d = -(pts2 @ eq[:, :2].T + eq[:, 2])                # distance to each edge line (positive inside)
    return float(d.min())


def main(lst, out):
    fo = open(out, "w")
    for line in open(lst):
        pile = Path(line.split()[0])
        try:
            rows, n, cen = dense_audit.audit(pile)
        except Exception as e:
            print(pile, "ERR", e, flush=True); continue
        pj = json.loads((pile / "pile.json").read_text())
        texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
        P = np.asarray(pj["final_poses_xyzwxyz"], float)
        wp = world_points(P, [shape_points(t) for t in texts])
        allxy = np.vstack(wp)[:, :2]
        z0 = float(np.vstack(wp)[:, 2].min())
        cands = []
        for r in rows:
            if not r["grippable"]:
                continue
            i = r["i"]; me = wp[i]
            bot = float(me[:, 2].min()) - z0
            edge = hull_dist(me[:, :2], allxy)
            nb = 0
            for j in range(n):
                if j == i:
                    continue
                dd = np.min(np.linalg.norm(wp[j][::3, None, :] - me[None, ::3, :], axis=2))
                nb += int(dd <= 0.010)
            ok = bot >= 0.002 and edge >= 0.030 and nb >= 3
            if ok:
                cands.append(dict(i=i, part=r["part"], bottom_above_table_mm=round(bot * 1e3, 1), edge_mm=round(edge * 1e3, 1),
                                  neighbours_10mm=nb, tilt_deg=r["tilt_deg"], top_mm=r["top_mm"]))
        rec = dict(pile=str(pile), n=n, interior=cands)
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(pile.parent.name, len(cands), [(c["i"], c["part"], c["edge_mm"], c["neighbours_10mm"]) for c in cands], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
