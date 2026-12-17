"""Solo-motion scan (production copy of outputs/pile-solo-scan/scan.py, same rule) with explicit rotation fields.
A body moves at a 30 fps frame if |w| > 0.05 rad/s or |v| > 2 mm/s. solo_s = last motion of the last mover minus the
last motion of every other body. Extra fields for that last mover (coordinator: 1860's solo was rotational):
  peak_w_rad_s / peak_v_mm_s   over its solo interval
  w_above_s                    time with |w| > 0.05 rad/s in the solo interval
  v_above_s                    time with |v| > 2 mm/s in the solo interval
  kind                         "rotation" (only w), "translation" (only v) or "both"
usage: python solo_scan.py OUT.jsonl PILE_DIR..."""
import json
import sys
from pathlib import Path

import numpy as np

W_TH, V_TH = 0.05, 0.002


def scan(pile: Path):
    g = np.load(pile / "generation-poses.npz")
    P = g["poses_xyzwxyz"].astype(np.float64)
    t = g["time_s"].astype(np.float64)
    ids = [str(x) for x in g["part_ids"]]
    live = ~np.isnan(P).any(axis=2)
    dt = np.diff(t)[:, None]
    q1, q0 = P[1:, :, 3:7], P[:-1, :, 3:7]
    w = 2 * np.arccos(np.clip(np.abs((q1 * q0).sum(-1)), 0, 1)) / dt
    v = np.linalg.norm(P[1:, :, :3] - P[:-1, :, :3], axis=-1) / dt
    both = live[1:] & live[:-1]
    moving = both & ((w > W_TH) | (v > V_TH))
    n = P.shape[1]
    last = np.array([t[np.nonzero(moving[:, i])[0].max() + 1] if moving[:, i].any() else -1.0 for i in range(n)])
    order = np.argsort(-last)
    top, second = order[0], order[1]
    solo = float(last[top] - last[second])
    qf = P[-1, top, 3:7]
    ang = np.degrees(2 * np.arccos(np.clip(np.abs((P[:, top, 3:7] * qf).sum(-1)), 0, 1)))
    ang = np.where(live[:, top], ang, np.nan)
    seg = ang[(t >= last[second]) & (t <= last[top])]
    peaks = [seg[k] for k in range(1, len(seg) - 1) if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1] and seg[k] > 0.05]
    bumps = sum(1 for a, b in zip(peaks, peaks[1:]) if b > 1.1 * a)
    m = both[:, top] & (t[1:] > last[second]) & (t[1:] <= last[top])
    wt, vt, d = w[m, top], v[m, top], np.diff(t)[m]
    w_s, v_s = float((d * (wt > W_TH)).sum()), float((d * (vt > V_TH)).sum())
    kind = "none" if solo <= 0 else ("both" if w_s > 0 and v_s > 0 else "rotation" if w_s > 0 else "translation")
    return {"pile": str(pile), "part": ids[top], "body": int(top), "last_s": float(last[top]),
            "others_last_s": float(last[second]), "solo_s": round(solo, 2), "peaks": len(peaks), "bumps": bumps,
            "peak_w_rad_s": round(float(wt.max()), 4) if len(wt) else 0.0,
            "peak_v_mm_s": round(float(vt.max()) * 1e3, 3) if len(vt) else 0.0,
            "w_above_s": round(w_s, 2), "v_above_s": round(v_s, 2), "kind": kind}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    with out.open("w") as f:
        for p in sys.argv[2:]:
            f.write(json.dumps(scan(Path(p))) + "\n")
