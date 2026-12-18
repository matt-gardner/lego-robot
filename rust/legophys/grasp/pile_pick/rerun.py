"""Re-run a recorded pick with its recorded env plus overrides: rerun.py RUN.npz OUT.npz KEY=VAL ...
(the env must be applied before legophys import, so this execs dense_run.py in a child)."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
d = np.load(sys.argv[1], allow_pickle=True)
res = json.loads(str(d["result"]))
env = dict(os.environ, PILE=res["pile"], TARGET=str(int(d["target"])))
if res.get("robot_file"):
    env["ROBOT_FILE"] = res["robot_file"]
for k, v in (res.get("env") or {}).items():
    if v is None:
        env.pop(k, None)
    else:
        env[k] = v
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    if v == "-":                 # KEY=- removes KEY from the recorded env
        env.pop(k, None); continue
    env[k] = v
sys.exit(subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), sys.argv[2]], env=env).returncode)
