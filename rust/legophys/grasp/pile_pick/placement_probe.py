"""Tile-92 checks for the coordinator: (a) initial contact gaps of one body in the arm world at two placements; (b) the same
rigid placements in a PILE-ONLY catalog world (no arm, rim via add_static_box), stepped S s.
usage: PILE=... BODY=92 placement_probe.py gaps|pileonly OFFX [S]"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["OFFX"] = sys.argv[2]; os.environ.setdefault("OFFY", "0"); os.environ.setdefault("PILE_YAW_DEG", "0")
import legophys, pile_pick
B = int(os.environ.get("BODY", "92"))
if sys.argv[1] == "gaps":
    w, robot, pj, texts, rim = pile_pick.build()
    pile_pick.control(w, w.joints()); w.step(1)
    rows = sorted([(int(a), int(b), float(g)) for a, b, g in w.current_contacts() if B + 1 in (a, b)])
    print(json.dumps(dict(config=legophys.CONFIG, offx=sys.argv[2], dt=w.dt, contacts_of_body=rows)))
else:
    pile = Path(os.environ["PILE"]); pj = json.loads((pile / "pile.json").read_text())
    texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    P = [pile_pick.place(p[:3], p[3:]) for p in pj["final_poses_xyzwxyz"]]
    w = legophys.World.from_catalog_part(texts[0], xyz=P[0][0].tolist(), wxyz=P[0][1].tolist())
    for t, (x, q) in zip(texts[1:], P[1:]):
        w.add_catalog_part(t, x.tolist(), q.tolist())
    for c, h in pj["scene"]["rim"]["boxes"]:
        w.add_static_box(pile_pick.place(c).tolist(), list(map(float, h)), pile_pick.yaw_quat())
    P0 = np.asarray(w.poses()); n = round(float(sys.argv[3]) / w.dt)
    w.step(n)
    D = np.linalg.norm(np.asarray(w.poses())[:, :3] - P0[:, :3], axis=1) * 1e3; top = np.argsort(-D)[:4]
    print(json.dumps(dict(config=legophys.CONFIG, offx=sys.argv[2], dt=w.dt, world="pile-only catalog",
                          moved=[[int(i), pj["plan"][i]["part_id"], round(float(D[i]), 3)] for i in top])))
