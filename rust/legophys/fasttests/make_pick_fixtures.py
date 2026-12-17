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
SRC = {("s63", "2ms"): (f"{S}/slipab/seed_00063_f147.npz", 0.002), ("s62", "2ms"): (f"{S}/slipab/seed_00062_f147.npz", 0.002),
       ("s63", "0p5ms"): (f"{P}/regression/rec05/s63.npz", 0.0005), ("s62", "0p5ms"): (f"{P}/regression/rec05/s62.npz", 0.0005)}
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
