"""Build fixtures/pick_s63_cmd.npz and pick_s62_cmd.npz from the recorded pp_record runs (slipab f147, harness
pick-survey @c00cdbe, fillet-servo b14e784 wheel, 2 ms) and copy the robot file. usage: make_pick_fixtures.py"""
import json, os, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
S = "/mnt/dockyard/lego-robot-data/outputs/physics-stress-impact/pick-survey/sparse-reach2"
for case, f in (("s63", "seed_00063_f147.npz"), ("s62", "seed_00062_f147.npz")):
    d = np.load(f"{S}/slipab/{f}", allow_pickle=True)
    res = json.loads(str(d["result"]))
    np.savez_compressed(os.path.join(HERE, "fixtures", f"pick_{case}_cmd.npz"), cmd=d["cmd"], tick_phase=d["tick_phase"],
                        target=int(d["target"]), goal_xy=np.asarray(d["goal"])[:2], source=f"{S}/slipab/{f}",
                        robot_sha256=res["robot_sha256"], pile=res["pile"])
shutil.copy(f"{S}/robot-b14e784.json", os.path.join(HERE, "fixtures", "robot-b14e784-6d84c235.json"))
print("ok")
