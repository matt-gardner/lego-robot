"""Work-energy attribution of a recorded pick: replay pp_record's per-tick commands in a fresh world (ledger wheel)
and run A's WorkEnergy accumulator over the ticks of chosen phases. Also checks the replay stays on the recorded
trajectory (max body pose deviation vs the npz at 30 fps frames).
usage: PILE=... ARM_DT=0.002 pick_energy.py RUN.npz PHASES(comma) OUT.json"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "fasttests"))
from pile_pick import build
from work_energy_window import WorkEnergy

d = np.load(sys.argv[1], allow_pickle=True)
phases = set(sys.argv[2].split(","))
cmd, ph = d["cmd"], [str(x) for x in d["tick_phase"]]
w, *_ = build()
acc = WorkEnergy(w)
on = [p in phases for p in ph]
last = max(i for i, x in enumerate(on) if x)
for i, q in enumerate(cmd[: last + 1]):
    import pile_pick as _pp
    _pp.control(w, q)   # same gravity feed-forward as pp_record's SmoothServo (cmd_log stores q*)
    if on[i]:
        acc.pre(w); w.step(1); acc.post(w)
    else:
        w.step(1)
rec_t = d["t"]; k = int(np.searchsorted(rec_t, w.time - 1e-9))
dev = float(np.linalg.norm(np.asarray(w.poses())[:, :3] - d["bodies"][min(k, len(rec_t) - 1)][:, :3], axis=1).max() * 1e3)
rep = acc.report()
rep.update(phases=sorted(phases), replay_end_t=w.time, replay_vs_record_max_dev_mm=dev,
           nearest_record_t=float(rec_t[min(k, len(rec_t) - 1)]))
json.dump(rep, open(sys.argv[3], "w"), indent=1)
print(json.dumps(rep, indent=1))
