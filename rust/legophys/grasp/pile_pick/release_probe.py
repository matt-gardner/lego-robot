"""Up-face tilt and height of the target through place/release/retract of a recorded run.
usage: release_probe.py RUN.npz"""
import json, sys
import numpy as np


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


d = np.load(sys.argv[1], allow_pickle=True)
T = int(d["target"]); B = d["bodies"][:, T]; ph = d["phase"]
R0 = rot(B[0, 3:]); k = int(np.argmax(np.abs(R0[2]))); s = np.sign(R0[2, k])
print("pose quat convention check: up-face tilt at t0 =", round(np.degrees(np.arccos(np.clip(abs(R0[2, k]), -1, 1))), 2))
for i in range(len(ph)):
    if ph[i] in ("transport", "place", "release", "retract", "rest") and (i % 4 == 0 or ph[i] != ph[i - 1]):
        R = rot(B[i, 3:])
        print(i, ph[i], "z_mm", round(B[i, 2] * 1e3, 2), "upface_tilt", round(np.degrees(np.arccos(np.clip(s * R[2, k], -1, 1))), 2))
