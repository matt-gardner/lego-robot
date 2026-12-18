"""Verification of a recorded dense pick (pp_record npz): replay the per-tick commands in a fresh world built the same
way (same env: PILE, OFFX/OFFY, PILE_YAW_DEG, ARM_DT, LEGOPHYS_*), and report
  - whole-system work-energy (A's WorkEnergy: sum dE vs arm work) over the transport/place phases (+reorient), and over
    the whole pick separately;
  - max speed of every non-target pile part per tick (ejection check, > 0.3 m/s flagged), with phase/time/part;
  - replay deviation vs the recording (max body position difference over all 30 fps frames, mm).
usage: (same env as the run) dense_verify.py RUN.npz OUT.json"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "fasttests"))
d = np.load(sys.argv[1], allow_pickle=True)
res = json.loads(str(d["result"]))
env = res.get("env") or {}
os.environ["PILE"] = res["pile"]
if res.get("robot_file"):
    os.environ["ROBOT_FILE"] = res["robot_file"]
os.environ["TARGET"] = str(int(d["target"]))
for k, v in env.items():                 # the recording's env wins (LEGOPHYS_* is read at legophys import)
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v
if os.environ.get("DV_PILE_YAW_DEG"):        # runs recorded before 2c: env held a 6-decimal yaw; pass the exact one
    os.environ["PILE_YAW_DEG"] = os.environ["DV_PILE_YAW_DEG"]
import legophys
if getattr(legophys, "CONFIG", None) != res.get("legophys_config"):
    sys.exit(f"CONFIG mismatch: replay {getattr(legophys, 'CONFIG', None)!r} vs recorded {res.get('legophys_config')!r}")
import pile_pick as _pp
from work_energy_window import WorkEnergy
_pp.PILE = Path(res["pile"])            # pile_pick read PILE at import
_pp.OFFSET[:] = [float(os.environ.get("OFFX", 0.22)), float(os.environ.get("OFFY", 0)), 0.0]
_pp.YAW[0] = float(np.radians(float(os.environ.get("PILE_YAW_DEG", "0"))))
T = int(d["target"])
cmd, ph = d["cmd"], [str(x) for x in d["tick_phase"]]
w, *_ = _pp.build()
TP = {"reorient", "transport", "place", "push", "view", "hold"}
acc_tp, acc_all = WorkEnergy(w), WorkEnergy(w)
rec_t = d["t"]; nxt = 0; dev = 0.0
vmax = (0.0, None, None, None)
mask = np.ones(len(w.poses()), bool); mask[T] = False
ids = np.nonzero(mask)[0]
frame_dev = []
for i, q in enumerate(cmd):
    _pp.control(w, q)
    on_all = ph[i] != "settle"
    acc_all.pre(w)
    if ph[i] in TP:
        acc_tp.pre(w)
    w.step(1)
    acc_all.post(w)
    if ph[i] in TP:
        acc_tp.post(w)
    V = np.linalg.norm(np.asarray(w.velocities())[mask, :3], axis=1)
    j = int(V.argmax())
    if V[j] > vmax[0]:
        vmax = (float(V[j]), int(ids[j]), ph[i], float(w.time))
    while nxt < len(rec_t) and rec_t[nxt] <= w.time + 1e-9:
        if abs(rec_t[nxt] - w.time) < 1e-9:
            e = float(np.linalg.norm(np.asarray(w.poses())[:, :3] - d["bodies"][nxt][:, :3], axis=1).max() * 1e3)
            dev = max(dev, e); frame_dev.append(e)
        nxt += 1
out = dict(run=sys.argv[1], legophys_config=getattr(legophys, "CONFIG", None), env={k: os.environ.get(k) for k in env},
           energy_transport_place=acc_tp.report(), energy_whole=acc_all.report(),
           max_other_part_speed_m_s=vmax[0], max_speed_part=vmax[1], max_speed_phase=vmax[2], max_speed_t=vmax[3],
           ejection_flag=vmax[0] > 0.3, replay_max_dev_mm=dev, replay_frames_compared=len(frame_dev))
for k in ("energy_transport_place", "energy_whole"):
    out[k]["excess_le_1uJ"] = out[k]["system_excess_uJ"] <= 1.0
_dflt = lambda o: o.item() if hasattr(o, "item") else str(o)
json.dump(out, open(sys.argv[2], "w"), indent=1, default=_dflt)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("dE_uJ", "W_arm_uJ", "system_excess_uJ", "excess_le_1uJ") if kk in v})
                  for k, v in out.items()}, indent=1, default=_dflt))
