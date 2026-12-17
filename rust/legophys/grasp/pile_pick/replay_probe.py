"""Replay determinism probe: replay RUN.npz commands for the first N ticks, with or without the impulse ledger, and
report the max body deviation vs the recording at every recorded frame (first frame where it exceeds 1e-9 m).
usage: replay_probe.py RUN.npz N ledger(0/1)"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
d = np.load(sys.argv[1], allow_pickle=True); res = json.loads(str(d["result"]))
os.environ["PILE"] = res["pile"]
if res.get("robot_file"):
    os.environ["ROBOT_FILE"] = res["robot_file"]
for k, v in (res.get("env") or {}).items():
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v
if os.environ.get("DV_PILE_YAW_DEG"):
    os.environ["PILE_YAW_DEG"] = os.environ["DV_PILE_YAW_DEG"]
import legophys
assert legophys.CONFIG == res["legophys_config"], (legophys.CONFIG, res["legophys_config"])
import pile_pick as _pp
w, *_ = _pp.build()
if sys.argv[3] == "1":
    w.configure_impulse_ledger(True)
N = int(sys.argv[2]); t = d["t"]; nxt = 1; first = None; mx = 0.0
for i, q in enumerate(d["cmd"][:N]):
    _pp.control(w, q); w.step(1)
    while nxt < len(t) and t[nxt] <= w.time + 1e-9:
        if abs(t[nxt] - w.time) < 1e-9:
            e = float(np.linalg.norm(np.asarray(w.poses())[:, :3] - d["bodies"][nxt][:, :3], axis=1).max())
            mx = max(mx, e)
            if e > 1e-9 and first is None:
                first = (float(w.time), str(d["phase"][nxt]), e)
        nxt += 1
print(json.dumps(dict(ticks=N, ledger=sys.argv[3], max_dev_m=mx, first_dev=first)))
