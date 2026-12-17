"""Convex decomposition of the SO-101 jaw VISUAL meshes (the real part surfaces) with CoACD, placed in each link frame
as in the MJCF geoms; reports hull count and max deviation (hull surface vs mesh) on the gripping faces.
usage: venvdecomp/bin/python jaw_decomp.py OUT.json [THRESH=0.02]"""
import json, sys
import numpy as np, trimesh, coacd
A = "/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/assets/"
def Rq(q):
    a, b, c, d = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1-2*(c*c+d*d), 2*(b*c-d*a), 2*(b*d+c*a)], [2*(b*c+d*a), 1-2*(b*b+d*d), 2*(c*d-b*a)], [2*(b*d-c*a), 2*(c*d+b*a), 1-2*(b*b+c*c)]])
# (link, stl, geom pos, geom quat wxyz, finger crop in link frame: lambda p -> bool, gripping face test)
JAWS = {
    4: ("wrist_roll_follower_so101_v1.stl", [0, -0.000218, 0.00095], [0, 1, 0, 0], lambda p: p[:, 2] < -0.037,
        lambda p: (p[:, 2] < -0.0995) & (np.abs(p[:, 1]) < 0.0045)),
    5: ("moving_jaw_so101_v1.stl", [0, 0, 0.0189], [1, 0, 0, 0], lambda p: p[:, 1] < -0.027,
        lambda p: (p[:, 1] < -0.0798) & (p[:, 2] > 0.016) & (p[:, 2] < 0.022)),
}
TH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
out = {}
for link, (stl, pos, quat, crop, face) in JAWS.items():
    m = trimesh.load(A + stl, force="mesh")
    V = m.vertices @ Rq(quat).T + np.asarray(pos)
    keep = crop(V)
    full = trimesh.Trimesh(V, m.faces, process=False)
    fk = np.all(keep[m.faces], axis=1)
    sub = trimesh.Trimesh(V, m.faces[fk], process=True)
    sub.remove_unreferenced_vertices()
    parts = coacd.run_coacd(coacd.Mesh(full.vertices, full.faces), threshold=TH, preprocess_mode="off")
    hulls = [np.asarray(v).tolist() for v, f in parts if crop(np.asarray(v)).any()]
    # deviation: gripping-face mesh points -> nearest hull surface (signed: + outside hull = hull misses mesh)
    P = sub.vertices[face(sub.vertices)]
    pts = trimesh.sample.sample_surface(sub, 20000)[0]; pts = np.vstack([pts[face(pts)], P])
    best = np.full(len(pts), np.inf)
    for h in hulls:
        H = trimesh.convex.convex_hull(np.asarray(h))
        d = trimesh.proximity.signed_distance(H, pts)   # + inside
        best = np.minimum(best, np.abs(d)) if False else np.minimum(best, np.where(d >= 0, 0.0, -d))
    # outward excess: hull points beyond the mesh on the face region
    over = 0.0
    for h in hulls:
        hp = np.asarray(h); sel = face(hp)
        if sel.any():
            over = max(over, float(np.max(-trimesh.proximity.signed_distance(full, hp[sel])).clip(min=0)))
    out[link] = {"stl": stl, "hulls": hulls, "n_face_pts": int(len(pts)),
                 "max_miss_mm": float(best.max() * 1e3), "max_proud_mm": over * 1e3}
    print(link, stl, "crop tris", int(fk.sum()), "hulls", len(hulls), "face pts", len(pts),
          "max mesh-outside-hulls mm", round(best.max() * 1e3, 4), "max hull-proud mm", round(over * 1e3, 4))
json.dump(out, open(sys.argv[1], "w"))
# legophys override (LEGOPHYS_JAW_HULLS): per link, MJCF collision leaves replaced by these hulls (link frame, m).
DROP = {4: [3, 4, 5, 6, 7, 8, 9, 10, 11], 5: [0, 1, 3, 4, 5, 6, 7]}
J = {"_justification": (
    "SO-101 jaw collision = CoACD (threshold 0.05, preprocess off) of the watertight visual meshes "
    "wrist_roll_follower_so101_v1.stl (link 4, crop z<-37 mm) and moving_jaw_so101_v1.stl (link 5, crop y<-27 mm) in "
    "the MJCF link frames, replacing the MJCF's proud tip spheres/capsule/stepped boxes (0.5-1.9 mm proud of the real "
    "faces) and coarse part meshes (coordinator decision). Fidelity (jaw_fid.py): tip gripping faces <= 0.002 mm; "
    "gripping-side max 1.43 / 0.65 mm only in recessed pockets >= 4 mm behind the tip plane (< 3% / 1% of that area "
    "> 0.1 mm), unreachable by a gripped part.")}
J.update({str(k): {"drop": DROP[k], "hulls": out[k]["hulls"]} for k in out})
json.dump(J, open(sys.argv[1].replace(".json", ".override.json"), "w"))
