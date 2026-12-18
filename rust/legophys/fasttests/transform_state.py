"""Rigidly transform a fasttests pile state (bodies + static boxes) about the world z axis, then translate.
usage: transform_state.py IN.json OUT.json OFFX_m OFFY_m YAW_deg     (table plane is z-invariant; z unchanged)"""
import json, sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
ox, oy, yaw = float(sys.argv[3]), float(sys.argv[4]), np.radians(float(sys.argv[5]))
c, s = np.cos(yaw), np.sin(yaw)
qz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def xf(p):
    return [c * p[0] - s * p[1] + ox, s * p[0] + c * p[1] + oy, p[2]]


st = json.load(open(src))
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; b["pose_xyz_wxyz"] = xf(p[:3]) + qmul(qz, p[3:])
    if b.get("vel"):
        v = b["vel"]; b["vel"] = [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2], c * v[3] - s * v[4], s * v[3] + c * v[4], v[5]]
for bx in st.get("static_boxes") or []:
    bx["center_m"] = xf(bx["center_m"]); bx["wxyz"] = qmul(qz, bx["wxyz"])
st["transform"] = {"offx_m": ox, "offy_m": oy, "yaw_deg": float(sys.argv[5])}
json.dump(st, open(dst, "w"))
print("wrote", dst, st["transform"])
