"""Compare base vs RELEASE_JAW reruns: cmp_release.py DIR"""
import glob, json, sys
import numpy as np
for f in sorted(glob.glob(sys.argv[1] + "/*_base.npz")):
    g = f.replace("_base.npz", ".npz")
    row = [f.split("/")[-1][:-9]]
    for h in (f, g):
        try:
            r = json.loads(str(np.load(h, allow_pickle=True)["result"]))
        except Exception:
            row.append("missing"); continue
        rc = r.get("release_check") or {}
        nb = r.get("neighbours") or {}
        row.append(f"placed={r.get('placed')} xy={r.get('final_xy_error_mm', 0):.2f} upTilt={r.get('final_up_face_tilt_deg', 0):.2f} "
                   f"rel={rc.get('outcome')} nb>1mm={nb.get('n_final_gt_1mm')} nbmax={nb.get('final_disp_mm_max', 0):.2f} dir={r.get('release_jaw_dir_xy')}")
    print(row[0]); print("  base:", row[1]); print("  jaw :", row[2])
