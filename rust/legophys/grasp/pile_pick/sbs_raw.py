"""Side-by-side of two pp_render raw dirs with the same T and H: sbs_raw.py OUT LEFT RIGHT (meta from LEFT, W summed).
Draws a centre cross-hair and the central-30% box on the RIGHT panel (the wrist view)."""
import json, os, sys
import numpy as np
out, a, b = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
ma, mb = json.load(open(os.path.join(a, "meta.json"))), json.load(open(os.path.join(b, "meta.json")))
assert ma["T"] == mb["T"] and ma["H"] == mb["H"], (ma["T"], mb["T"], ma["H"], mb["H"])
H, Wa, Wb = ma["H"], ma["W"], mb["W"]
fa, fb = open(os.path.join(a, "frames.rgb"), "rb"), open(os.path.join(b, "frames.rgb"), "rb")
fo = open(os.path.join(out, "frames.rgb"), "wb")
x0, x1, y0, y1 = int(Wb * .35), int(Wb * .65), int(H * .35), int(H * .65)
for t in range(ma["T"]):
    A = np.frombuffer(fa.read(H * Wa * 3), np.uint8).reshape(H, Wa, 3)
    B = np.frombuffer(fb.read(H * Wb * 3), np.uint8).reshape(H, Wb, 3).copy()
    c = np.array([255, 255, 0], np.uint8)
    B[y0, x0:x1] = c; B[y1, x0:x1] = c; B[y0:y1, x0] = c; B[y0:y1, x1] = c
    B[H // 2, Wb // 2 - 8:Wb // 2 + 8] = c; B[H // 2 - 8:H // 2 + 8, Wb // 2] = c
    fo.write(np.concatenate([A, B], axis=1).tobytes())
ma["W"] = Wa + Wb
json.dump(ma, open(os.path.join(out, "meta.json"), "w"))
print("wrote", out, ma["W"], "x", H, ma["T"], "frames")
