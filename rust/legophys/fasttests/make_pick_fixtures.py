"""Build the pick regression fixtures from recorded pp_record runs and copy the robot file.
  2 ms   : slipab f147 runs (harness pick-survey @c00cdbe, fillet-servo b14e784 wheel) - the original failure recording.
  0.5 ms : NATIVE 0.5 ms recordings with the live harness (coordinator: replaying 2 ms commands at 0.5 ms does not test
           0.5 ms), helper/impacts/s63-regression pp_record, B's exact-release wheel xr2 (LEGOPHYS_PROFILE=exact),
           same pile/target/goal/heading, outputs/physics-stress-impact/pick-survey/regression/rec05/.
usage: make_pick_fixtures.py"""
import json, os, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
P = "/mnt/dockyard/lego-robot-data/outputs/physics-stress-impact/pick-survey"
S = f"{P}/sparse-reach2"
SRC = {(c, t): (f"{P}/regression/rec5ac/{c}_{t}.npz", 0.002 if t == "2ms" else 0.0005) for c in ("s63", "s62") for t in ("2ms", "0p5ms")}
# rec5ac (coordinator: open-loop commands must match the servo model they replay on): all 4 re-recorded LIVE with this
# branch's pp_record on B's exact-release 5ac03122 wheel (PROFILE=exact, JAW_PARALLEL=1, same pile/target/goal; headings
# 1.1 / -17.9 as before). Earlier sources: 2 ms slipab f147 (fillet-servo b14e784), 0.5 ms rec05 (xr2).
for (case, tag), (f, cdt) in SRC.items():
    if not os.path.exists(f):
        print("missing", f); continue
    d = np.load(f, allow_pickle=True)
    res = json.loads(str(d["result"]))
    name = f"pick_{case}_cmd.npz" if tag == "2ms" else f"pick_{case}_cmd_{tag}.npz"
    np.savez_compressed(os.path.join(HERE, "fixtures", name), cmd=d["cmd"], tick_phase=d["tick_phase"], cmd_dt=cdt,
                        target=int(d["target"]), goal_xy=np.asarray(d["goal"])[:2], source=f,
                        robot_sha256=res["robot_sha256"], pile=res["pile"], engine=res.get("engine"),
                        legophys_config=str(res.get("legophys_config")))
    print(name, len(d["cmd"]), "ticks at", cdt)
shutil.copy(f"{S}/robot-b14e784.json", os.path.join(HERE, "fixtures", "robot-b14e784-6d84c235.json"))
