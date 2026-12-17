"""Gripping-side fidelity of jaw hulls: sample each hull surface; for samples whose hull outward normal faces the
brick (fixed jaw +x, moving jaw -x in link frame, within 60 deg), report the max distance outside the real mesh.
usage: venvdecomp/bin/python jaw_fid.py HULLS.json"""
import json, sys
import numpy as np, trimesh
sys.argv, H = sys.argv[:1] + ["/tmp/x"], json.load(open(sys.argv[1]))
exec(open("/workspace/probes/jaw_decomp.py").read().split("TH =")[0])
FACING = {4: np.array([1., 0, 0]), 5: np.array([-1., 0, 0])}
for link, (stl, pos, quat, crop, face) in JAWS.items():
    m = trimesh.load(A + stl, force="mesh"); V = m.vertices @ Rq(quat).T + np.asarray(pos); full = trimesh.Trimesh(V, m.faces, process=False)
    worst, total = 0., 0
    for h in H[str(link)]["hulls"]:
        C = trimesh.convex.convex_hull(np.asarray(h))
        pts, fi = trimesh.sample.sample_surface(C, 4000)
        sel = (C.face_normals[fi] @ FACING[link] > 0.5) & crop(pts)
        if not sel.any(): continue
        d = -trimesh.proximity.signed_distance(full, pts[sel]); total += len(h)
        worst = max(worst, float(d.max()))
    print(link, "hulls", len(H[str(link)]["hulls"]), "verts", total, "gripping-side max outside mesh mm", round(worst * 1e3, 3))
