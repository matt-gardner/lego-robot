"""Classify unsettled pile failures from 1 kHz-class native data (gate unchanged).

For each failed attempt: restore its end-state world.snapshot on the SAME build, step
1 s (500 ticks at dt 2 ms) recording every body each tick, take the worst-path body and
report path, NET displacement, envelope, and dominant frequency/amplitude (FFT of its
detrended position along the principal axis). The original gate values from pile.json
(same-run last-1 s window) are reported alongside.
Classes: REAL_MOVER net >= 0.1 mm; JITTER net < 0.02 mm (path from oscillation); CREEP otherwise.
usage: classify_failures.py RUN_DIR OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native
import hashlib

run, out = Path(sys.argv[1]), Path(sys.argv[2])
native = hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()
rows = []
for d in sorted(list(run.glob("seed_*/failed_attempt_*")) + list(run.glob("failed_attempt_*"))):
    p = json.loads((d / "pile.json").read_text())
    rec = {"pile": str(d.relative_to(run)), "gate_path_mm": p["settlement"].get("worst_path_m", 0) * 1e3,
           "gate_envelope_mm": p["settlement"].get("worst_envelope_m", 0) * 1e3,
           "checks_failed": [k for k, v in (p.get("checks") or {}).items() if v is False]}
    if p["engine"]["native_sha256"] != native:
        rec["skipped"] = f"snapshot written by native {p['engine']['native_sha256'][:12]}, running {native[:12]}"
        rows.append(rec)
        continue
    w = legophys.World.restore((d / "world.snapshot").read_bytes())
    X = []
    for _ in range(500):
        w.step(1)
        X.append(np.asarray(w.poses())[:, :3])
    X = np.asarray(X)  # [500, n, 3]
    path = np.linalg.norm(np.diff(X, axis=0), axis=2).sum(0)
    i = int(np.argmax(path))
    x = X[:, i, :]
    net = float(np.linalg.norm(x[-1] - x[0]))
    env = float(np.linalg.norm(x.max(0) - x.min(0)))
    xc = x - x.mean(0)
    u = np.linalg.svd(xc, full_matrices=False)[2][0]
    s = xc @ u
    s = s - np.polyval(np.polyfit(np.arange(len(s)), s, 1), np.arange(len(s)))
    spec = np.abs(np.fft.rfft(s))
    f = np.fft.rfftfreq(len(s), d=w.dt)
    k = int(np.argmax(spec[1:]) + 1)
    rec.update(part=p["plan"][i]["part_id"], body_index=i, path_mm=float(path[i]) * 1e3, net_mm=net * 1e3,
               envelope_mm=env * 1e3, dominant_hz=float(f[k]), osc_amplitude_mm=float(2 * spec[k] / len(s)) * 1e3)
    rec["class"] = "REAL_MOVER" if net >= 1e-4 else ("JITTER" if net < 2e-5 else "CREEP")
    rec["window"] = "1 s continuation from the saved end state (same build)"
    rows.append(rec)
    print(json.dumps({k: rec.get(k) for k in ("pile", "class", "part", "path_mm", "net_mm", "dominant_hz", "osc_amplitude_mm")}), flush=True)
from collections import Counter
summary = {"run": str(run), "native": native, "counts": Counter(r.get("class", "skipped") for r in rows), "rows": rows}
out.write_text(json.dumps(summary, indent=1, default=dict))
print(json.dumps({"counts": summary["counts"]}))
